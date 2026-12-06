"""Optimiser scalability timing and the investment case.

Scalability: the per cluster-day two-stage LP is solved for 5, 10, 20 and 50
clusters (extra clusters are copies of the five real ones with demand, RE and
price perturbed by +/-15%) and for 1, 10 and 50 scenarios. Clusters are
independent LPs, so a re-solve cycle grows linearly with clusters; LP size
grows linearly with scenarios. Times are single-core wall clock; the
production cycle can also fan out across cores.

Economics: INR 40 Cr build, annual EBITDA uplift vs baseline (AI operating
cost already netted), payback in months, 5-year NPV at 12%.
"""
from __future__ import annotations

import time
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

import config as C
from demand import Scenario
from simulate import cluster_day_item, plan_cluster_day, prepare

CLUSTER_COUNTS = (5, 10, 20, 50)
SCENARIO_COUNTS = (1, 10, 50)


def _items_for(P: Dict, policy: C.Policy, day: int, n_clusters: int,
               n_scen: int) -> List[Dict]:
    """Optimiser inputs for ``n_clusters`` synthetic clusters on one day."""
    rng = np.random.default_rng([C.SEED, 555, n_clusters])
    out = []
    for i in range(n_clusters):
        it = cluster_day_item(P, policy, day, i % len(C.CLUSTERS))
        if i >= len(C.CLUSTERS):
            f = 1.0 + 0.15 * rng.uniform(-1, 1, size=3)
            it = dict(it, dfc_base=it["dfc_base"] * f[0], re_q=it["re_q"] * f[1],
                      price_q=it["price_q"] * f[2], pool=it["pool"] * f[0],
                      flex_cap=it["flex_cap"] * f[0])
        it["n_scen"] = n_scen
        out.append(it)
    return out


def time_optimiser(scn: Scenario, policy: C.Policy, day: int, repeats: int = 2) -> pd.DataFrame:
    """Wall-clock time of one re-solve cycle for each cluster / scenario count."""
    pol = replace(policy, pricing="static")      # one LP per cluster-day
    P = prepare(scn, pol)
    rows = []
    for s in SCENARIO_COUNTS:
        for n in CLUSTER_COUNTS:
            items = _items_for(P, pol, day, n, s)
            best = np.inf
            for _ in range(repeats):
                t0 = time.perf_counter()
                ok = all([plan_cluster_day(it)["ok"] for it in items])   # solve every cluster
                best = min(best, time.perf_counter() - t0)
            rows.append({
                "clusters": n, "scenarios": s, "seconds_per_cycle": best,
                "ms_per_cluster": 1000 * best / n, "all_solved": ok,
                "lp_variables_per_cluster": 4 * C.HOURS + 1 + s * (9 * C.HOURS + 2 * (C.HOURS + 1)),
                "share_of_hourly_cycle": best / 3600.0,
                "with_pricing_loop_seconds": best * C.PRICING_MAX_ITER,
                "parallel_seconds_est": best / C.N_WORKERS,
            })
    return pd.DataFrame(rows)


def linearity(df: pd.DataFrame) -> Dict[int, float]:
    """R^2 of a straight-line fit of cycle time vs cluster count, per scenario count."""
    out = {}
    for s, g in df.groupby("scenarios"):
        x, y = g["clusters"].to_numpy(float), g["seconds_per_cycle"].to_numpy()
        a, b = np.polyfit(x, y, 1)
        out[int(s)] = float(1 - ((y - (a * x + b)) ** 2).sum() / ((y - y.mean()) ** 2).sum())
    return out


def economics(ebitda_cr: Dict[str, float], seed_p10_uplift: Optional[Dict[str, float]] = None,
              baseline: str = "baseline") -> pd.DataFrame:
    """Simple and conservative investment cases for each AI policy vs the baseline.

    Simple: INR 40 Cr build, full uplift from year 1. Conservative: build +25%
    contingency, benefits ramp 40% / 75% / 100%, 20% of the uplift attributed to
    changes that would happen anyway. Downside: conservative economics on the
    P10 uplift across seeds. Implementation opex (pack-logistics vans, data and
    staff, shift incentives) is already inside the AI EBITDA.
    """
    rows = []
    disc = np.array([1 / (1 + C.DISCOUNT_RATE) ** y for y in range(1, C.NPV_YEARS + 1)])
    ramp = np.array(C.BENEFIT_RAMP[:C.NPV_YEARS])
    build_c = C.AI_BUILD_CR * (1 + C.BUILD_CONTINGENCY)

    def payback(build: float, flows: np.ndarray) -> float:
        cum = -build
        for y, f in enumerate(flows):
            if f > 0 and cum + f >= 0:
                return 12 * (y + (-cum) / f)
            cum += f
        return float("inf")

    for name, e in ebitda_cr.items():
        if name == baseline:
            continue
        uplift = e - ebitda_cr[baseline]
        cons_flows = uplift * (1 - C.ATTRIBUTION_HAIRCUT) * ramp
        row = {"policy": name, "annual_ebitda_uplift_cr": uplift,
               "simple_build_cr": C.AI_BUILD_CR,
               "simple_payback_months": payback(C.AI_BUILD_CR, np.full(C.NPV_YEARS, uplift)),
               "simple_npv_5y_cr": -C.AI_BUILD_CR + uplift * disc.sum(),
               "conservative_build_cr": build_c,
               "conservative_payback_months": payback(build_c, cons_flows),
               "conservative_npv_5y_cr": -build_c + (cons_flows * disc).sum()}
        if seed_p10_uplift and name in seed_p10_uplift:
            u10 = seed_p10_uplift[name]
            f10 = u10 * (1 - C.ATTRIBUTION_HAIRCUT) * ramp
            row.update({"downside_p10_uplift_cr": u10,
                        "downside_payback_months": payback(build_c, f10),
                        "downside_npv_5y_cr": -build_c + (f10 * disc).sum()})
        rows.append(row)
    return pd.DataFrame(rows)
