"""Strategic procurement mix: RE contract size, wind share and evening forward block.

The daily LP already chooses among DAM, G-DAM, RTM and DISCOM time-of-day
supply. Contract-level choices are annual, so they are made here by a sweep:
every combination of RE size multiplier, added wind share and evening forward
block is simulated under the full AI policy on sampled days, both in the
central world and with IEX prices +30% (forward and RE prices stay fixed, as
they are contracted ahead). The score weights the stress world by
STRESS_WEIGHT, a simple risk-adjusted EBITDA.
"""
from __future__ import annotations

import itertools
from concurrent.futures import Executor
from dataclasses import replace
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

import config as C
from demand import Scenario, subset_scenario
from simulate import kpis, simulate


def sweep(scn: Scenario, fixed_opex_cr: float, executor: Optional[Executor] = None,
          day_step: int = C.SWEEP_DAY_STEP) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Evaluate every contract option; return the table and the chosen option."""
    sub = subset_scenario(scn, np.arange(0, scn.weather.shape[0], day_step))
    _, ai, _, _ = C.build_policies(dict(re_mult=1.0, wind_shift=0.0, block_share=0.0))
    rows = []
    for rm, ws, bs in itertools.product(C.SWEEP_RE_MULT, C.SWEEP_WIND_SHIFT, C.SWEEP_BLOCK_SHARE):
        row = {"re_mult": rm, "wind_shift": ws, "block_share": bs}
        for label, scale in (("base", 1.0), ("stress", 1.3)):
            p = replace(ai, name=f"sweep_{label}", re_mult=rm, wind_shift=ws, block_share=bs,
                        price_scale=scale)
            k = kpis(simulate(sub, p, executor), fixed_opex_cr, True)
            row[f"{label}_ebitda_cr"] = k["ebitda_cr"] * day_step      # annualised
            row[f"{label}_margin"] = k["ebitda_margin"]
            if label == "base":
                row["green_share"] = k["green_share_of_input"]
                row["re_wasted_pct"] = k["re_wasted_pct"]
        row["score_cr"] = ((1 - C.STRESS_WEIGHT) * row["base_ebitda_cr"]
                           + C.STRESS_WEIGHT * row["stress_ebitda_cr"])
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("score_cr", ascending=False).reset_index(drop=True)
    best = df.iloc[0]
    choice = {"re_mult": float(best.re_mult), "wind_shift": float(best.wind_shift),
              "block_share": float(best.block_share)}
    df["chosen"] = df.index == 0
    return df, choice
