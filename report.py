"""README and console tables generated from the run's actual results."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

import config as C

SENS_COLS: List[str] = ["reliability", "losses", "ebitda_margin", "ebitda_cr", "revenue_cr",
                        "power_cost_per_kwh", "price_response_demand_change_pct"]


def pct(x: float, d: int = 1) -> str:
    return f"{100 * x:.{d}f}%"


def md_table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Plain GitHub-markdown table."""
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def seed_ranges(seeds: pd.DataFrame) -> pd.DataFrame:
    """Mean, P10, P90 and min of each KPI across seeds, plus the share of seeds meeting targets."""
    rows = []
    for pol, g in seeds.groupby("policy", sort=False):
        row = {"policy": pol, "n_seeds": len(g)}
        for m in ("reliability", "losses", "ebitda_margin", "ebitda_cr"):
            v = g[m].to_numpy()
            row.update({f"{m}_mean": v.mean(), f"{m}_p10": np.percentile(v, 10),
                        f"{m}_p90": np.percentile(v, 90), f"{m}_min": v.min(), f"{m}_max": v.max()})
        row["share_meeting_reliability"] = float((g.reliability >= C.TARGET_RELIABILITY).mean())
        row["share_meeting_losses"] = float((g.losses <= C.TARGET_LOSSES).mean())
        row["share_meeting_margin"] = float((g.ebitda_margin > C.TARGET_MARGIN).mean())
        rows.append(row)
    return pd.DataFrame(rows)


HEADLINE_HEADER = ["policy", "reliability v1 / v2 / v3", "losses v3", "EBITDA margin v1 / v2 / v3",
                   "EBITDA Cr v3", "reliability across seeds (P10-P90)", "margin across seeds (P10-P90)"]


def headline_rows(kp: Dict[str, Dict[str, float]], ss: Optional[pd.DataFrame] = None) -> List[List[str]]:
    rows = []
    for name in ("baseline", "ai", "ai_conservative"):
        v1, v2, v3 = C.V1_RESULTS[name], C.V2_RESULTS[name], kp[name]
        rr = mr = "-"
        if ss is not None and name in set(ss.policy):
            r = ss.set_index("policy").loc[name]
            rr = f"{pct(r.reliability_p10)} - {pct(r.reliability_p90)}"
            mr = f"{pct(r.ebitda_margin_p10)} - {pct(r.ebitda_margin_p90)}"
        rows.append([name, f"{pct(v1['reliability'])} / {pct(v2['reliability'])} / **{pct(v3['reliability'])}**",
                     pct(v3["losses"]),
                     f"{pct(v1['ebitda_margin'])} / {pct(v2['ebitda_margin'])} / **{pct(v3['ebitda_margin'])}**",
                     f"{v3['ebitda_cr']:,.0f}", rr, mr])
    return rows


def headline_text(kp: Dict[str, Dict[str, float]], ss: Optional[pd.DataFrame] = None) -> str:
    """Fixed-width v1 / v2 / v3 headline table for the console."""
    df = pd.DataFrame(headline_rows(kp, ss), columns=HEADLINE_HEADER).replace(r"\*\*", "", regex=True)
    return ("Headline results - v1: assumed errors, deterministic LP | v2: trained forecasts, "
            "stochastic LP, iterated pricing | v3: in-LP pricing, procurement portfolio, "
            "conservative economics, seeds\n" + df.to_string(index=False))


def write_readme(path: str, summary: pd.DataFrame, levers: pd.DataFrame, fm: pd.DataFrame,
                 sens: pd.DataFrame, scal: pd.DataFrame, econ: pd.DataFrame,
                 lin: Dict[int, float], info: Dict[str, float],
                 kp: Dict[str, Dict[str, float]], ss: pd.DataFrame, sweep: pd.DataFrame,
                 choice: Dict[str, float]) -> None:
    """Write README.md with assumptions, results and limitations."""
    pol = summary[summary.scope == "policy"].set_index("policy")
    a, cs = pol.loc["ai"], pol.loc["ai_conservative"]
    fmi = fm.set_index("target")
    s5 = scal[(scal.clusters == 5) & (scal.scenarios == 50)].iloc[0]
    s50 = scal[(scal.clusters == 50) & (scal.scenarios == 50)].iloc[0]
    e_ai = econ.set_index("policy").loc["ai"]
    e_cs = econ.set_index("policy").loc["ai_conservative"]
    clu = summary[summary.scope == "cluster"]
    wx = summary[summary.scope == "weather"]

    def tick(ok: bool) -> str:
        return "yes" if ok else "**no**"

    req = md_table(
        ["Case-study requirement", "Where it is modelled", "Output"],
        [["End-to-end AI strategy (forecast -> optimise -> price -> operate)",
          "`run.py` pipeline: `forecasting.py` -> `dispatch.py` <-> `pricing.py` -> `simulate.py`",
          "`results/summary.csv`, `results/levers.csv`, charts 1-2"],
         ["AI/ML demand forecasting", "`forecasting.py` (HistGradientBoosting P10/P50/P90)",
          "`results/forecast_metrics.csv`, chart 5"],
         ["Pricing optimisation (dynamic, +/-20% band)", "`pricing.py` + `dispatch.py` (price ladder inside the LP, "
          "pass-through)", "`results/summary.csv` (tariff_band_max), `results/sensitivity.csv`"],
         ["Dynamic bidding and procurement (IEX, DISCOMs, RE)", "`dispatch.py` (DAM, G-DAM, RTM, DISCOM ToD), "
          "`procurement.py` (RE size/mix, forward block)", "`results/procurement_sweep.csv`, `results/bid_curve_example.csv`"],
         ["Storage management and dynamic bidding", "`dispatch.py` (two-stage stochastic LP, bid curve)",
          "`results/bid_curve_example.csv`, charts 4 and 6"],
         ["Weather-driven RE supply and charging-load variance",
          "`data_gen.py` (PV and wind physics, heat-driven demand, day types)",
          "`data/hourly_dataset_5y.csv.gz`, chart 3, weather rows of `summary.csv`"],
         ["Cluster-level demand patterns", "`data_gen.py` (segments, seasonality, weekends, festivals), "
          "`demand.py` (lognormal hub shares)", "cluster rows of `summary.csv`, chart 8"],
         ["Storage, degradation and grid-connection constraints",
          "`dispatch.py` (SoC 15-92% x SoH, 0.5C, 5% reserve, 900 MW, degradation cost, kVA charge)",
          "`reserve_compliance` in `summary.csv`, chart 9"],
         ["Clearly defined assumptions", "`config.py` (every number), table below", "this README"],
         ["Simulation / scenario justification of scalability and economics",
          "`scalability.py`, `simulate.py`, `run.py` (seeds)", "`results/scalability.csv`, `results/economics.csv`, "
          "`results/sensitivity.csv`, `results/seeds.csv`, `results/seed_ranges.csv`, charts 7 and 10"]])

    head = md_table(HEADLINE_HEADER, headline_rows(kp, ss))

    res_rows = []
    for n in ("baseline", "ai", "ai_conservative"):
        r = pol.loc[n]
        res_rows.append([n, pct(r.reliability), pct(r.losses), pct(r.ebitda_margin),
                         f"{r.ebitda_cr:,.0f}", f"{r.revenue_cr:,.0f}", f"{r.power_cost_per_kwh:.2f}",
                         pct(r.re_wasted_pct), pct(r.re_share_of_input), pct(r.reserve_compliance, 1),
                         pct(r.tariff_band_max)])
    res = md_table(["policy", "reliability", "losses", "EBITDA margin", "EBITDA Cr/yr", "revenue Cr/yr",
                    "power cost INR/kWh", "RE wasted", "RE share of input", "reserve compliance",
                    "max day-on-day tariff move"], res_rows)

    lev = md_table(["step", "reliability", "losses", "EBITDA margin", "EBITDA Cr"],
                   [[r.step, pct(r.reliability), pct(r.losses), pct(r.ebitda_margin), f"{r.ebitda_cr:,.0f}"]
                    for r in levers.itertuples()])

    fct = md_table(["target", "model MAPE (P50)", "naive MAPE", "improvement", "P10-P90 coverage"],
                   [[t, pct(r.model_mape_p50), pct(r.naive_mape_same_hour_last_week),
                     pct(r.mape_improvement_pct, 0), pct(r.p10_p90_coverage, 0)]
                    for t, r in fmi.iterrows()])

    def grp(df: pd.DataFrame, col: str) -> str:
        cats = list(dict.fromkeys(df[col]))
        rows = []
        for c_ in cats:
            g = df[df[col] == c_].set_index("policy")
            rows.append([c_.replace("_", " "), pct(g.loc["baseline"].reliability),
                         pct(g.loc["ai"].reliability), pct(g.loc["baseline"].ebitda_margin),
                         pct(g.loc["ai"].ebitda_margin), pct(g.loc["ai_conservative"].ebitda_margin),
                         tick(g.loc["ai"].ebitda_margin > C.TARGET_MARGIN),
                         tick(g.loc["ai_conservative"].ebitda_margin > C.TARGET_MARGIN)])
        return md_table([col, "reliability base", "reliability AI", "margin base", "margin AI",
                         "margin AI cons.", "AI > 12%?", "AI cons. > 12%?"], rows)

    loss = md_table(["policy", "conversion", "distribution", "idle / self-discharge",
                     "battery round trip", "inventory change / other", "total"],
                    [[n, pct(pol.loc[n].loss_conversion_pct), pct(pol.loc[n].loss_distribution_pct),
                      pct(pol.loc[n].loss_idle_pct), pct(pol.loc[n].loss_storage_pct),
                      pct(pol.loc[n].loss_other_pct), pct(pol.loc[n].losses)]
                     for n in ("baseline", "ai", "ai_conservative")])

    sen = md_table(["case", "reliability", "losses", "EBITDA margin", "EBITDA Cr", "min cluster margin",
                    "min weather margin", "demand change from pricing"],
                   [[r.case, pct(r.reliability), pct(r.losses), pct(r.ebitda_margin), f"{r.ebitda_cr:,.0f}",
                     pct(r.min_cluster_margin), pct(r.min_weather_margin),
                     pct(r.price_response_demand_change_pct)] for r in sens.itertuples()])

    sca = md_table(["clusters", "scenarios", "seconds / cycle (1 core)", "ms / cluster", "share of hour"],
                   [[int(r.clusters), int(r.scenarios), f"{r.seconds_per_cycle:.2f}",
                     f"{r.ms_per_cluster:.0f}", pct(r.share_of_hourly_cycle, 3)] for r in scal.itertuples()])

    eco = md_table(["policy", "annual EBITDA uplift Cr", "simple payback (mo)", "simple 5-yr NPV Cr",
                    "conservative payback (mo)", "conservative 5-yr NPV Cr", "P10-seed uplift Cr",
                    "downside payback (mo)", "downside 5-yr NPV Cr"],
                   [[r.policy, f"{r.annual_ebitda_uplift_cr:,.0f}", f"{r.simple_payback_months:.1f}",
                     f"{r.simple_npv_5y_cr:,.0f}", f"{r.conservative_payback_months:.1f}",
                     f"{r.conservative_npv_5y_cr:,.0f}", f"{r.downside_p10_uplift_cr:,.0f}",
                     f"{r.downside_payback_months:.1f}", f"{r.downside_npv_5y_cr:,.0f}"]
                    for r in econ.itertuples()])
    sw = md_table(["RE size", "wind share", "evening forward block", "EBITDA Cr (central)",
                   "EBITDA Cr (IEX +30%)", "margin (IEX +30%)", "green share", "score Cr", "chosen"],
                  [[f"x{r.re_mult:.2f}", f"+{100 * r.wind_shift:.0f} pp", f"{100 * r.block_share:.0f}%",
                    f"{r.base_ebitda_cr:,.0f}", f"{r.stress_ebitda_cr:,.0f}", pct(r.stress_margin),
                    pct(r.green_share), f"{r.score_cr:,.0f}", "**yes**" if r.chosen else ""]
                   for r in sweep.itertuples()])
    sd = md_table(["policy", "reliability mean (min - max)", "losses mean", "margin mean (min - max)",
                   "EBITDA Cr mean (P10 - P90)", "seeds meeting reliability", "seeds meeting margin"],
                  [[r.policy, f"{pct(r.reliability_mean)} ({pct(r.reliability_min)} - {pct(r.reliability_max)})",
                    pct(r.losses_mean), f"{pct(r.ebitda_margin_mean)} ({pct(r.ebitda_margin_min)} - "
                    f"{pct(r.ebitda_margin_max)})", f"{r.ebitda_cr_mean:,.0f} ({r.ebitda_cr_p10:,.0f} - "
                    f"{r.ebitda_cr_p90:,.0f})", pct(r.share_meeting_reliability, 0),
                    pct(r.share_meeting_margin, 0)] for r in ss.itertuples()])

    assumptions = md_table(["Area", "Assumption", "Value"], [
        ["Network", "Clusters / hubs", "5 metros x 24 hubs; capacity split evenly across a cluster's hubs"],
        ["Network", "Installed capacity", "1,200 MW (720 DC + 480 swap); deliverable 40% of nameplate"],
        ["Network", "Storage", "360 MWh stationary (0.5C = 180 MW) + 240 MWh swap packs"],
        ["Network", "Grid connection", "900 MW sanctioned, split by cluster share"],
        ["Reserve", "Uncommitted reserve", "5% of charger capacity (60 MW) and 30 MWh of storage, hard constraints"],
        ["Storage", "SoC window / efficiency", "15-92% x SoH; 95% one-way (90% round trip)"],
        ["Storage", "SoH in year 5", f"stationary {info['y5_soh_stationary']:.3f}, packs {info['y5_soh_packs']:.3f} "
         "(2.4%/yr fade, heat-accelerated; packs refreshed annually)"],
        ["Storage", "Degradation cost", "INR 2.20/kWh stationary discharge, INR 3.10/kWh pack-to-hub"],
        ["Demand", "Network demand (year 5)", f"{info['y5_demand_mwh_day']:,.0f} MWh/day, 8%/yr growth in history"],
        ["Demand", "Segments", "retail 35% (INR 17.5), ride-hailing 40% (INR 14.8), logistics 25% (INR 12.6)"],
        ["Demand", "Flexible share", "10% / 20% / 60%; 70% of flex leaves the top-40% hours (AI)"],
        ["Demand", "Heat effect", "+12-18% above 38 C (x cluster heat sensitivity 0.8-1.25)"],
        ["Demand", "Hub dispersion", "lognormal hub shares sigma 0.7, raw draws capped at P99; capacity "
         "split evenly; 6% hub-hour noise"],
        ["Weather", "Day types (realised)", f"normal {pct(info['freq_normal'], 0)}, monsoon {pct(info['freq_monsoon'], 0)}, "
         f"heatwave {pct(info['freq_heatwave'], 0)}, wind-lull/price spike {pct(info['freq_wind_lull_price_spike'], 0)}"],
        ["RE", "PV / wind physics", "eta*A*G*[1-0.004(Tcell-25)], Tcell=T+25G/1000; wind cut-in 3.5, rated 12, cut-out 25 m/s"],
        ["RE", "Contract", f"take-or-pay INR 4.50/kWh, sized at {C.RE_CONTRACT_FRACTION:.2f} x demand "
         f"({info['y5_re_mwh_day']:,.0f} MWh/day)"],
        ["Market", "IEX DAM landed price", "INR 4.2-4.6 solar hours, ~6 night, 9.5-10.2 evening; MCP cap 10 + 1.2 landed; "
         "+3%/C above 35 C; evening x1.4 heatwave, x1.6 wind-lull"],
        ["Market", "RTM / imbalance", "buy at 1.35x DAM; surplus DAM energy resold at 0.8x"],
        ["Market", "Demand charge", "INR 250/kVA-month on each cluster's monthly peak draw (PF 0.95)"],
        ["Pricing", "Band / ramp", "+/-20% of the reference (previous-day average) tariff; INR 1.50/kWh per hour"],
        ["Pricing", "Elasticities", "retail -0.45 (30% shifts hours), ride-hailing fleets -0.75 (80%), logistics -0.35 (60%)"],
        ["Costs", "Variable opex", "INR 0.85/kWh served (0.90 on heatwave days); standby INR 0.20/kWh of readiness"],
        ["Costs", "Fixed opex", f"INR {info['fixed_opex_cr']:,.0f} Cr/yr, calibrated so baseline margin = 11%"],
        ["Costs", "AI", f"INR {C.AI_COST_CR_PER_DAY} Cr/day operating cost; INR {C.AI_BUILD_CR:.0f} Cr build"],
        ["Optimiser", "Scenarios / VoLL", f"{C.N_SCENARIOS} scenarios per cluster-day from P10/P50/P90; VoLL INR {C.VOLL:.0f}/kWh"],
        ["Losses", "Conversion / distribution / idle", "baseline 5.8 / 2.4 / 0.8%; AI 4.6 / 2.0 / 0.4%"],
        ["Baseline", "Rules", "naive forecast, packs spread with 48% hub error, fixed battery 00-05 charge / "
         "18-22 discharge, RE surplus curtailed, static tariffs, readiness = forecast x 1.05"],
        ["Conservative", "Stress", "model forecast errors x1.67, hub pack error 25%, re-routing 20%"],
    ])

    text = f"""# EV energy network: AI decision framework (forecast, dispatch, bidding, pricing)

This package answers the case study end to end. It builds a five-year synthetic hourly history for an
Indian EV charging and battery-swap operator (5 metro clusters, 1,200 MW, 600 MWh of storage, 900 MW grid,
~35% open-access RE). It trains quantile forecasters on years 1-4 and tests them on year 5. It then simulates
year 5 hour by hour across 120 hubs: once under today's rule-based operation, and once under an AI policy that
combines the forecasts, pack positioning, flexible-load shifting, hub re-routing, a two-stage stochastic
procurement and storage LP, and dual-based dynamic pricing. Both policies run on identical random draws
(seed {C.SEED}). Every KPI, chart and table below is produced by `python run.py`.

## How to run

```bash
pip install -r requirements.txt && python run.py
```

The full run takes about {info['total_s'] / 60:.0f} minutes on 8 cores. It covers forecast training, the
procurement sweep, the lever steps, the sensitivities and {len(C.SEEDS)} independent seeds, and writes `results/`,
`data/hourly_dataset_5y.csv.gz` and `../ev_energy_sim.zip`. Set `QUICK=1` for a two-minute smoke test on sampled days.

## What changed in v3

v3 adds the four improvements recommended after v2:

1. **Pricing is solved inside the optimiser (`pricing.py`, `dispatch.py`).** v2 iterated duals -> prices ->
   demand response -> LP up to 3 times, and only about 60% of cluster-days converged. v3 adds a 9-step price
   ladder (-20% ... +20%) per hour and segment to the stochastic LP, which now maximises expected margin.
   Demand at each step follows the segment elasticity, so prices, demand response and dispatch are optimised
   together in a single exact solve. scipy's HiGHS interface has no QP solver, so the ladder keeps the
   problem linear; a discrete tariff menu is also how dynamic EV tariffs are published. The constraints are:
   - competitive parity: each day's demand-weighted average tariff is at most an anchor;
   - a ramp limit of INR 1.50/kWh per hour;
   - an own-hour energy band, so most of the response re-times demand rather than adding or losing sessions.
2. **Procurement portfolio (`procurement.py`, `dispatch.py`).** The daily LP now also chooses green DAM (G-DAM)
   energy and DISCOM time-of-day supply (INR 5.6 / 7.0 / 8.4 per kWh, capped at 20% of the connection). It
   holds a soft 35% green-energy share, with RECs at INR 1/kWh for any shortfall. A strategic sweep
   ({len(sweep)} contract options x 2 price worlds) picks the RE contract size, its wind share and an evening
   forward block by risk-adjusted EBITDA: {100 * (1 - C.STRESS_WEIGHT):.0f}% weight on the central world and
   {100 * C.STRESS_WEIGHT:.0f}% on IEX +30%. Chosen: RE x{choice['re_mult']:.2f}, wind share
   +{100 * choice['wind_shift']:.0f} pp, evening forward block {100 * choice['block_share']:.0f}% of average
   demand. An **energy-cost pass-through** moves each cluster-day's tariff anchor by that day's own expected
   IEX cost change per delivered kWh, divided by the average tariff and capped at +/-10%, in the same spirit
   as a fuel and power purchase cost adjustment. IEX-exposed energy is forecast load less RE, forward-block
   energy and DISCOM supply; the change is measured against last year's same-hour price. Because it is
   cost-based, a well-hedged policy passes through less. Two earlier v3 runs used a fixed share of the
   market-price change (45%, then 17%). Both over-recovered for the hedged AI policy, so margins *rose*
   under IEX +30%.
3. **Conservative economics (`scalability.py`).** The AI EBITDA now carries implementation opex:
   - INR {C.AI_OPS_FIXED_CR:.0f} Cr/yr for pack-logistics vans, data and staff;
   - a {100 * C.SHIFT_INCENTIVE:.0f}% incentive on time-shifted fleet energy;
   - the INR {C.AI_COST_CR_PER_DAY} Cr/day AI operating cost.

   The investment case is reported three ways:
   - **simple**: as in v2;
   - **conservative**: build +{100 * C.BUILD_CONTINGENCY:.0f}% contingency, benefits ramping
     {', '.join(f'{100 * r:.0f}%' for r in C.BENEFIT_RAMP[:3])}, and {100 * C.ATTRIBUTION_HAIRCUT:.0f}% of
     the uplift treated as happening anyway;
   - **downside**: the conservative case applied to the P10 uplift across seeds.
4. **Robustness across seeds (`run.py`).** {len(C.SEEDS)} independent synthetic worlds, each with its own
   weather, demand, hub draws and retrained forecasters (a faster training setting), simulated on every
   {C.SEED_DAY_STEP}rd day of year 5. Headline KPIs are reported as P10-P90 ranges.

## Requirement map

{req}

## Framework

1. **Forecast** (`forecasting.py`): P10/P50/P90 gradient-boosted quantile models for cluster demand, RE output
   and IEX price. Inputs are 24 h and 168 h lags, calendar features and a day-ahead weather forecast.
2. **Optimise and price** (`dispatch.py`, `pricing.py`): for each cluster-day, a two-stage stochastic LP over
   10 scenarios sampled from the quantiles. Decided up front and shared across scenarios: DAM and G-DAM
   purchases, customer prices (the ladder), flexible-energy placement, DC and pack readiness and the billed
   peak. Decided per scenario: RTM and DISCOM draws, battery and pack dispatch, curtailment and unmet demand
   at VoLL. The same LP produces a stepwise DAM bid curve per hour.
3. **Procure** (`procurement.py`): the annual contract mix (RE size and mix, forward block), chosen by sweep.
4. **Operate** (`simulate.py`): hub service with readiness, the 40% deliverable capacity, the 5% reserve,
   pack positioning and re-routing. Settlement is RE first, then the day-ahead position (DAM + G-DAM +
   forward), with DISCOM or RTM for any shortfall and resale for any surplus. It also applies a monthly kVA
   charge and real-time pack top-ups.

## Headline results (year 5, test year)

{head}

- v1: assumed forecast errors, deterministic LP, +6%/-8% pricing rule.
- v2: trained forecasts, stochastic LP, iterated duals -> prices pricing.
- v3: this version.

The seed columns show the P10-P90 range across {len(C.SEEDS)} independent synthetic worlds, each simulated on
sampled days.

{res}

Against the targets:

- **Reliability:** AI reaches {pct(a.reliability)} against the >= 89.7% target. Met:
  {tick(a.reliability >= C.TARGET_RELIABILITY)}. Across seeds it meets the target in
  {pct(ss.set_index('policy').loc['ai'].share_meeting_reliability, 0)} of worlds.
- **Losses:** {pct(a.losses)} against the <= 8% target. Met: {tick(a.losses <= C.TARGET_LOSSES)}.
- **EBITDA margin by cluster:** above 12% in every cluster:
  {tick(clu[clu.policy == 'ai'].ebitda_margin.min() > C.TARGET_MARGIN)} (lowest
  {pct(clu[clu.policy == 'ai'].ebitda_margin.min())}).
- **EBITDA margin by weather type:** above 12% in every type:
  {tick(wx[wx.policy == 'ai'].ebitda_margin.min() > C.TARGET_MARGIN)} (lowest
  {pct(wx[wx.policy == 'ai'].ebitda_margin.min())}, on
  {wx[wx.policy == 'ai'].sort_values('ebitda_margin').weather.iloc[0].replace('_', ' ')} days).
- **Conservative case:** {pct(cs.reliability)} reliability and a {pct(cs.ebitda_margin)} margin.

### Version history

- **v1 -> v2.** The reserve moved to charger capacity, demand became heat-driven, and the naive forecast's
  real error (8.3%) replaced the assumed 15%. kVA demand charges and standby costs were added, and the +6%
  peak surcharge was dropped in favour of revenue-neutral pricing. A single extreme hub draw in Bengaluru
  (7.8x average demand on 1/24 of capacity) was capped at the lognormal P99. Taken literally, the requested
  markup mu(1+1/|eps|) has no finite optimum when |eps| < 1, so prices are anchored to the reference tariff
  instead.
- **v2 -> v3.** Reliability moves {pct(C.V2_RESULTS['ai']['reliability'])} -> {pct(a.reliability)} and the margin
  {pct(C.V2_RESULTS['ai']['ebitda_margin'])} -> {pct(a.ebitda_margin)}. Pricing inside the LP moves fleet
  charging to cheap hours, and DISCOM time-of-day supply replaces expensive evening RTM and DAM energy. The
  sweep chose {'an evening forward block of ' + format(choice['block_share'], '.0%') + ' of average demand' if choice['block_share'] > 0 else 'no evening forward block (the pass-through and DISCOM supply already hedge the stress case)'}
  and an RE contract of x{choice['re_mult']:.2f} with +{100 * choice['wind_shift']:.0f} pp wind. These gains are
  partly offset by the new implementation opex and the shift incentives, both now charged against AI EBITDA.

## AI levers, added one at a time

{lev}

## Forecasting (train years 1-4, test year 5)

{fct}

RE MAPE is computed on hours with output above 5% of peak (it is undefined at night). WAPE over all hours is
in `forecast_metrics.csv`. The P10-P90 band covers {pct(fmi.loc['demand'].p10_p90_coverage, 0)} of demand
outcomes against a nominal 80%, so the quantiles are slightly over-confident. The simulation feeds the model's
real hour-by-hour errors into AI procurement and readiness, and the naive forecast's real errors into the baseline.

## Margins by cluster and weather type

{grp(clu, 'cluster')}

{grp(wx, 'weather')}

## Losses by component (share of input energy)

{loss}

## Sensitivity (AI policy unless noted)

{sen}

How to read these cases:

- **VoLL** changes little. With 10 scenarios, the optimiser already commits readiness close to the highest
  scenario, because standby costs only INR {C.STANDBY_COST}/kWh.
- **IEX prices +30%** is the main risk. With the v3 hedges (forward block, wind share, DISCOM supply,
  pass-through) the AI margin is {pct(sens.set_index('case').loc['IEX prices +30%'].ebitda_margin)}. Without
  the contract hedge it is {pct(sens.set_index('case').loc['IEX +30%, no procurement hedge'].ebitda_margin)},
  and the baseline falls to {pct(sens.set_index('case').loc['IEX prices +30% (baseline)'].ebitda_margin)}.
- **IEX +30%, no procurement hedge** shows what the forward block and wind share are worth under the same
  stress.
- **No energy-cost pass-through** isolates the tariff-anchor adjustment.
- All sensitivities run on every 2nd day. Compare them with the "Base AI (same days)" row, not with the
  full-year headline.

## Scalability and economics

{sca}

Solve time grows linearly with clusters (R^2 of a linear fit = {min(lin.values()):.3f} or higher) and roughly
linearly with scenarios. One re-solve of 5 clusters x 50 scenarios takes {s5.seconds_per_cycle:.1f}s on one core,
{pct(s5.share_of_hourly_cycle, 2)} of the hourly decision cycle. 50 clusters x 50 scenarios takes
{s50.seconds_per_cycle:.0f}s, still well inside the hour, and the clusters can be solved in parallel.

{eco}

Even under conservative economics, the AI programme (INR {C.AI_BUILD_CR * (1 + C.BUILD_CONTINGENCY):.0f} Cr
including contingency) pays back in {e_ai.conservative_payback_months:.1f} months, with a 5-year NPV at 12% of
INR {e_ai.conservative_npv_5y_cr:,.0f} Cr. In the downside case (conservative economics on the P10 uplift
across seeds) the payback is {e_ai.downside_payback_months:.1f} months and the NPV INR
{e_ai.downside_npv_5y_cr:,.0f} Cr. With the conservative operating policy, the payback is
{e_cs.conservative_payback_months:.1f} months.

## Procurement sweep (sampled days, AI policy)

{sw}

## Robustness across {len(C.SEEDS)} independent worlds

{sd}

Each seed regenerates five years of weather, demand, prices and hub draws, and retrains the forecasters.
Fixed opex is recalibrated so that each world's baseline margin is 11%, and each world is simulated on every
{C.SEED_DAY_STEP}rd day of year 5.

## Assumptions

{assumptions}

## Outputs

- `results/summary.csv`: KPIs per policy (baseline, ai, ai_conservative), plus a row for each weather type and
  each cluster. Also includes reserve compliance, tariff-band check, losses by component and cost breakdowns.
- `results/levers.csv`, `results/forecast_metrics.csv`, `results/bid_curve_example.csv`, `results/sensitivity.csv`,
  `results/scalability.csv`, `results/economics.csv`, `results/run_info.csv`.
- Charts: `1_kpi_vs_target`, `2_reliability_waterfall`, `3_margin_by_weather`, `4_heatwave_day_delhi`,
  `5_forecast_test_week`, `6_dam_bid_curve`, `7_scalability`, `8_margin_by_cluster`, `9_losses_by_component`.
- `data/hourly_dataset_5y.csv.gz`: the five-year hourly dataset ({info['dataset_mb']:.1f} MB).

## Limitations

- **Synthetic data.** All data is synthetic, calibrated to the case's parameters rather than estimated from the
  operator's logs. The physics and market shapes are stylised; real PV and wind would need site-level models.
- **Stochastic LP, not the full model.** The optimiser is a two-stage stochastic LP per cluster-day, a tractable
  stand-in for a full multi-stage stochastic MILP. It has no unit commitment, integer swap-pack logistics or
  rolling intraday re-optimisation. Battery dispatch in settlement uses the scenario-average plan, with
  real-time pack top-ups as the only recourse.
- **Separate service and energy layers.** Hub service (capacity, positioning, routing) and the energy LP are
  coupled through cluster-level service ratios rather than solved jointly at hub level.
- **Forecast information.** Day-ahead forecasts use the 24 h lag, which slightly flatters accuracy for hours
  after the 10:00 bid deadline. Weather forecasts are actual weather plus noise.
- **Pricing assumptions.** Elasticities and their shift/own-hour split are assumptions. The price ladder is
  a 9-step discrete menu: the LP may mix adjacent steps, which acts as a piecewise-linear demand curve. The
  +/-20% band is applied around the reference tariff, and the ex-post day-on-day check is reported.
- **Procurement prices.** DISCOM time-of-day tariffs, the G-DAM premium, the forward-block premium and the
  REC price are stylised assumptions. The contract sweep evaluates sampled days and a coarse grid.
- **Seed runs.** The extra seeds use faster forecaster training and every 3rd day, so their ranges show
  robustness rather than precise point estimates.
- **Calibration choices.** Fixed opex is calibrated so the baseline margin is 11%. Demand charges ignore the
  minimum billing demand on the 900 MW contract. Reserve compliance is 100% because the reserve is a hard
  constraint, not a measured outcome.
"""
    with open(path, "w") as f:
        f.write(text)
