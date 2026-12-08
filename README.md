# EV energy network: AI decision framework (forecast, dispatch, bidding, pricing)

This package presents an end-to-end quantitative solution and simulation framework developed for Round 2
(Final Case Study Round) of the **Naukri Campus Engineers' Ring of Honour (EROH) 2026**, earning **All India
Rank #117**. 
It builds a five-year synthetic hourly history for an
Indian EV charging and battery-swap operator (5 metro clusters, 1,200 MW, 600 MWh of storage, 900 MW grid,
~35% open-access RE). It trains quantile forecasters on years 1-4 and tests them on year 5. It then simulates
year 5 hour by hour across 120 hubs: once under today's rule-based operation, and once under an AI policy that
combines the forecasts, pack positioning, flexible-load shifting, hub re-routing, a two-stage stochastic
procurement and storage LP, and dual-based dynamic pricing. Both policies run on identical random draws
(seed 7). Every KPI, chart and table below is produced by `python run.py`.

## Competition Result — Naukri Campus Engineers' Ring of Honour 2026

| Metric | Result |
| :--- | :--- |
| **Round 2 Final Rank** | **All India Rank #117** (Top 500 National Finalist;Rank #1 from NIT Rourkela) |
| **Round 1 Rank** | #2,376 National (#21 Institute) |
| **Public Leaderboard** | [View Official Round 2 Leaderboard](https://www.naukri.com/campus/contests/scholarship-for-engineering-students/leaderboard) |

![Naukri Campus EROH 2026 Round 2 Leaderboard](./EROH_Round2_Result.jpeg)

## How to run

```bash
pip install -r requirements.txt && python run.py
```

The full run takes about 21 minutes on 8 cores. It covers forecast training, the
procurement sweep, the lever steps, the sensitivities and 5 independent seeds, and writes `results/`,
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
   (12 contract options x 2 price worlds) picks the RE contract size, its wind share and an evening
   forward block by risk-adjusted EBITDA: 75% weight on the central world and
   25% on IEX +30%. Chosen: RE x1.20, wind share
   +15 pp, evening forward block 0% of average
   demand. An **energy-cost pass-through** moves each cluster-day's tariff anchor by that day's own expected
   IEX cost change per delivered kWh, divided by the average tariff and capped at +/-10%, in the same spirit
   as a fuel and power purchase cost adjustment. IEX-exposed energy is forecast load less RE, forward-block
   energy and DISCOM supply; the change is measured against last year's same-hour price. Because it is
   cost-based, a well-hedged policy passes through less. Two earlier v3 runs used a fixed share of the
   market-price change (45%, then 17%). Both over-recovered for the hedged AI policy, so margins *rose*
   under IEX +30%.
3. **Conservative economics (`scalability.py`).** The AI EBITDA now carries implementation opex:
   - INR 24 Cr/yr for pack-logistics vans, data and staff;
   - a 5% incentive on time-shifted fleet energy;
   - the INR 0.05 Cr/day AI operating cost.

   The investment case is reported three ways:
   - **simple**: as in v2;
   - **conservative**: build +25% contingency, benefits ramping
     40%, 75%, 100%, and 20% of
     the uplift treated as happening anyway;
   - **downside**: the conservative case applied to the P10 uplift across seeds.
4. **Robustness across seeds (`run.py`).** 5 independent synthetic worlds, each with its own
   weather, demand, hub draws and retrained forecasters (a faster training setting), simulated on every
   3rd day of year 5. Headline KPIs are reported as P10-P90 ranges.

## Requirement map

| Case-study requirement | Where it is modelled | Output |
|---|---|---|
| End-to-end AI strategy (forecast -> optimise -> price -> operate) | `run.py` pipeline: `forecasting.py` -> `dispatch.py` <-> `pricing.py` -> `simulate.py` | `results/summary.csv`, `results/levers.csv`, charts 1-2 |
| AI/ML demand forecasting | `forecasting.py` (HistGradientBoosting P10/P50/P90) | `results/forecast_metrics.csv`, chart 5 |
| Pricing optimisation (dynamic, +/-20% band) | `pricing.py` + `dispatch.py` (price ladder inside the LP, pass-through) | `results/summary.csv` (tariff_band_max), `results/sensitivity.csv` |
| Dynamic bidding and procurement (IEX, DISCOMs, RE) | `dispatch.py` (DAM, G-DAM, RTM, DISCOM ToD), `procurement.py` (RE size/mix, forward block) | `results/procurement_sweep.csv`, `results/bid_curve_example.csv` |
| Storage management and dynamic bidding | `dispatch.py` (two-stage stochastic LP, bid curve) | `results/bid_curve_example.csv`, charts 4 and 6 |
| Weather-driven RE supply and charging-load variance | `data_gen.py` (PV and wind physics, heat-driven demand, day types) | `data/hourly_dataset_5y.csv.gz`, chart 3, weather rows of `summary.csv` |
| Cluster-level demand patterns | `data_gen.py` (segments, seasonality, weekends, festivals), `demand.py` (lognormal hub shares) | cluster rows of `summary.csv`, chart 8 |
| Storage, degradation and grid-connection constraints | `dispatch.py` (SoC 15-92% x SoH, 0.5C, 5% reserve, 900 MW, degradation cost, kVA charge) | `reserve_compliance` in `summary.csv`, chart 9 |
| Clearly defined assumptions | `config.py` (every number), table below | this README |
| Simulation / scenario justification of scalability and economics | `scalability.py`, `simulate.py`, `run.py` (seeds) | `results/scalability.csv`, `results/economics.csv`, `results/sensitivity.csv`, `results/seeds.csv`, `results/seed_ranges.csv`, charts 7 and 10 |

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

| policy | reliability v1 / v2 / v3 | losses v3 | EBITDA margin v1 / v2 / v3 | EBITDA Cr v3 | reliability across seeds (P10-P90) | margin across seeds (P10-P90) |
|---|---|---|---|---|---|---|
| baseline | 78.5% / 79.3% / **79.3%** | 9.4% | 11.0% / 11.0% / **11.0%** | 290 | 77.3% - 79.8% | 10.9% - 11.2% |
| ai | 90.6% / 91.9% / **91.6%** | 7.5% | 20.6% / 16.7% / **20.9%** | 642 | 89.5% - 91.7% | 20.6% - 20.9% |
| ai_conservative | 86.3% / 88.8% / **88.5%** | 7.5% | 19.4% / 15.3% / **19.6%** | 582 | 86.1% - 88.7% | 19.1% - 19.3% |

- v1: assumed forecast errors, deterministic LP, +6%/-8% pricing rule.
- v2: trained forecasts, stochastic LP, iterated duals -> prices pricing.
- v3: this version.

The seed columns show the P10-P90 range across 5 independent synthetic worlds, each simulated on
sampled days.

| policy | reliability | losses | EBITDA margin | EBITDA Cr/yr | revenue Cr/yr | power cost INR/kWh | RE wasted | RE share of input | reserve compliance | max day-on-day tariff move |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 79.3% | 9.4% | 11.0% | 290 | 2,637 | 7.33 | 5.0% | 36.9% | 100.0% | 0.0% |
| ai | 91.6% | 7.5% | 20.9% | 642 | 3,066 | 6.36 | 0.8% | 40.9% | 100.0% | 3.4% |
| ai_conservative | 88.5% | 7.5% | 19.6% | 582 | 2,968 | 6.40 | 1.1% | 42.2% | 100.0% | 5.9% |

Against the targets:

- **Reliability:** AI reaches 91.6% against the >= 89.7% target. Met:
  yes. Across seeds it meets the target in
  80% of worlds.
- **Losses:** 7.5% against the <= 8% target. Met: yes.
- **EBITDA margin by cluster:** above 12% in every cluster:
  yes (lowest
  19.9%).
- **EBITDA margin by weather type:** above 12% in every type:
  yes (lowest
  18.3%, on
  wind lull price spike days).
- **Conservative case:** 88.5% reliability and a 19.6% margin.

### Version history

- **v1 -> v2.** The reserve moved to charger capacity, demand became heat-driven, and the naive forecast's
  real error (8.3%) replaced the assumed 15%. kVA demand charges and standby costs were added, and the +6%
  peak surcharge was dropped in favour of revenue-neutral pricing. A single extreme hub draw in Bengaluru
  (7.8x average demand on 1/24 of capacity) was capped at the lognormal P99. Taken literally, the requested
  markup mu(1+1/|eps|) has no finite optimum when |eps| < 1, so prices are anchored to the reference tariff
  instead.
- **v2 -> v3.** Reliability moves 91.9% -> 91.6% and the margin
  16.7% -> 20.9%. Pricing inside the LP moves fleet
  charging to cheap hours, and DISCOM time-of-day supply replaces expensive evening RTM and DAM energy. The
  sweep chose no evening forward block (the pass-through and DISCOM supply already hedge the stress case)
  and an RE contract of x1.20 with +15 pp wind. These gains are
  partly offset by the new implementation opex and the shift incentives, both now charged against AI EBITDA.

## AI levers, added one at a time

| step | reliability | losses | EBITDA margin | EBITDA Cr |
|---|---|---|---|---|
| baseline | 79.3% | 9.4% | 11.0% | 290 |
| + forecasting | 79.8% | 9.4% | 9.9% | 263 |
| + pack positioning | 85.2% | 9.4% | 11.8% | 334 |
| + time shifting | 86.2% | 9.4% | 12.2% | 350 |
| + hub routing | 90.6% | 9.4% | 12.5% | 374 |
| + stochastic dispatch | 90.9% | 9.5% | 14.9% | 448 |
| + efficiency ops | 90.9% | 7.5% | 16.1% | 483 |
| + price optimisation | 91.6% | 7.5% | 19.7% | 602 |
| + procurement mix | 91.6% | 7.5% | 20.9% | 642 |

## Forecasting (train years 1-4, test year 5)

| target | model MAPE (P50) | naive MAPE | improvement | P10-P90 coverage |
|---|---|---|---|---|
| demand | 5.5% | 8.3% | 33% | 76% |
| re | 13.3% | 31.8% | 58% | 79% |
| price | 4.5% | 7.3% | 39% | 72% |

RE MAPE is computed on hours with output above 5% of peak (it is undefined at night). WAPE over all hours is
in `forecast_metrics.csv`. The P10-P90 band covers 76% of demand
outcomes against a nominal 80%, so the quantiles are slightly over-confident. The simulation feeds the model's
real hour-by-hour errors into AI procurement and readiness, and the naive forecast's real errors into the baseline.

## Margins by cluster and weather type

| cluster | reliability base | reliability AI | margin base | margin AI | margin AI cons. | AI > 12%? | AI cons. > 12%? |
|---|---|---|---|---|---|---|---|
| Delhi NCR | 80.1% | 92.7% | 10.9% | 21.4% | 20.2% | yes | yes |
| Mumbai MMR | 80.1% | 92.1% | 11.3% | 20.9% | 19.6% | yes | yes |
| Bengaluru | 74.0% | 86.9% | 9.8% | 19.9% | 18.1% | yes | yes |
| Hyderabad | 83.3% | 95.8% | 11.4% | 21.3% | 20.3% | yes | yes |
| Chennai | 80.1% | 91.5% | 11.8% | 21.2% | 19.9% | yes | yes |

| weather | reliability base | reliability AI | margin base | margin AI | margin AI cons. | AI > 12%? | AI cons. > 12%? |
|---|---|---|---|---|---|---|---|
| normal | 79.4% | 92.0% | 11.2% | 20.9% | 19.6% | yes | yes |
| monsoon | 81.1% | 92.8% | 15.1% | 23.1% | 21.7% | yes | yes |
| heatwave | 76.7% | 89.1% | 7.0% | 20.5% | 19.3% | yes | yes |
| wind lull price spike | 78.6% | 90.7% | 7.2% | 18.3% | 16.6% | yes | yes |

## Losses by component (share of input energy)

| policy | conversion | distribution | idle / self-discharge | battery round trip | inventory change / other | total |
|---|---|---|---|---|---|---|
| baseline | 5.8% | 2.4% | 0.8% | 0.4% | -0.0% | 9.4% |
| ai | 4.6% | 2.0% | 0.4% | 0.4% | 0.1% | 7.5% |
| ai_conservative | 4.6% | 2.0% | 0.4% | 0.4% | 0.2% | 7.5% |

## Sensitivity (AI policy unless noted)

| case | reliability | losses | EBITDA margin | EBITDA Cr | min cluster margin | min weather margin | demand change from pricing |
|---|---|---|---|---|---|---|---|
| Base AI (same days) | 91.6% | 7.5% | 21.0% | 323 | 20.2% | 18.4% | 0.3% |
| VoLL INR 15/kWh | 91.3% | 7.5% | 21.1% | 324 | 20.1% | 18.5% | 0.3% |
| VoLL INR 60/kWh | 91.7% | 7.5% | 20.9% | 321 | 20.1% | 18.3% | 0.3% |
| Elasticity -50% | 91.3% | 7.6% | 20.4% | 312 | 19.5% | 17.8% | 0.3% |
| Elasticity +50% | 91.8% | 7.5% | 21.5% | 329 | 20.7% | 18.9% | 0.0% |
| IEX prices +30% | 90.4% | 7.5% | 20.3% | 317 | 19.6% | 16.3% | -1.5% |
| IEX +30%, no procurement hedge | 90.3% | 7.5% | 18.7% | 293 | 18.0% | 16.1% | -1.7% |
| IEX prices +30% (baseline) | 79.3% | 9.4% | 1.1% | 14 | 0.5% | -4.6% | 0.0% |
| No energy-cost pass-through | 91.7% | 7.5% | 20.9% | 320 | 20.1% | 17.6% | 0.4% |
| Raw hub draw, no P99 cap (baseline) | 76.6% | 9.4% | 9.8% | 125 | 2.7% | 6.1% | 0.0% |
| Raw hub draw, no P99 cap | 89.7% | 7.5% | 20.4% | 307 | 17.0% | 17.9% | 0.3% |

How to read these cases:

- **VoLL** changes little. With 10 scenarios, the optimiser already commits readiness close to the highest
  scenario, because standby costs only INR 0.2/kWh.
- **IEX prices +30%** is the main risk. With the v3 hedges (forward block, wind share, DISCOM supply,
  pass-through) the AI margin is 20.3%. Without
  the contract hedge it is 18.7%,
  and the baseline falls to 1.1%.
- **IEX +30%, no procurement hedge** shows what the forward block and wind share are worth under the same
  stress.
- **No energy-cost pass-through** isolates the tariff-anchor adjustment.
- All sensitivities run on every 2nd day. Compare them with the "Base AI (same days)" row, not with the
  full-year headline.

## Scalability and economics

| clusters | scenarios | seconds / cycle (1 core) | ms / cluster | share of hour |
|---|---|---|---|---|
| 5 | 1 | 0.06 | 12 | 0.002% |
| 10 | 1 | 0.11 | 11 | 0.003% |
| 20 | 1 | 0.19 | 9 | 0.005% |
| 50 | 1 | 0.48 | 10 | 0.013% |
| 5 | 10 | 0.26 | 52 | 0.007% |
| 10 | 10 | 0.52 | 52 | 0.014% |
| 20 | 10 | 1.03 | 51 | 0.029% |
| 50 | 10 | 2.51 | 50 | 0.070% |
| 5 | 50 | 1.98 | 395 | 0.055% |
| 10 | 50 | 4.47 | 447 | 0.124% |
| 20 | 50 | 8.42 | 421 | 0.234% |
| 50 | 50 | 20.48 | 410 | 0.569% |

Solve time grows linearly with clusters (R^2 of a linear fit = 0.999 or higher) and roughly
linearly with scenarios. One re-solve of 5 clusters x 50 scenarios takes 2.0s on one core,
0.05% of the hourly decision cycle. 50 clusters x 50 scenarios takes
20s, still well inside the hour, and the clusters can be solved in parallel.

| policy | annual EBITDA uplift Cr | simple payback (mo) | simple 5-yr NPV Cr | conservative payback (mo) | conservative 5-yr NPV Cr | P10-seed uplift Cr | downside payback (mo) | downside 5-yr NPV Cr |
|---|---|---|---|---|---|---|---|---|
| ai | 352 | 1.4 | 1,228 | 5.3 | 758 | 338 | 5.6 | 725 |
| ai_conservative | 292 | 1.6 | 1,012 | 6.4 | 620 | 272 | 6.9 | 574 |

Even under conservative economics, the AI programme (INR 50 Cr
including contingency) pays back in 5.3 months, with a 5-year NPV at 12% of
INR 758 Cr. In the downside case (conservative economics on the P10 uplift
across seeds) the payback is 5.6 months and the NPV INR
725 Cr. With the conservative operating policy, the payback is
6.4 months.

## Procurement sweep (sampled days, AI policy)

| RE size | wind share | evening forward block | EBITDA Cr (central) | EBITDA Cr (IEX +30%) | margin (IEX +30%) | green share | score Cr | chosen |
|---|---|---|---|---|---|---|---|---|
| x1.20 | +15 pp | 0% | 658 | 646 | 20.6% | 43.7% | 655 | **yes** |
| x1.20 | +15 pp | 30% | 650 | 644 | 20.7% | 43.8% | 649 |  |
| x1.00 | +15 pp | 0% | 640 | 615 | 19.6% | 39.5% | 634 |  |
| x1.00 | +15 pp | 30% | 634 | 618 | 19.8% | 39.5% | 630 |  |
| x1.20 | +0 pp | 0% | 630 | 621 | 19.8% | 42.6% | 628 |  |
| x1.20 | +0 pp | 30% | 624 | 625 | 20.0% | 42.6% | 625 |  |
| x0.85 | +15 pp | 0% | 626 | 590 | 18.8% | 37.2% | 617 |  |
| x0.85 | +15 pp | 30% | 620 | 594 | 19.0% | 37.2% | 613 |  |
| x1.00 | +0 pp | 0% | 618 | 596 | 19.0% | 38.1% | 613 |  |
| x1.00 | +0 pp | 30% | 613 | 602 | 19.3% | 38.1% | 610 |  |
| x0.85 | +0 pp | 0% | 607 | 572 | 18.2% | 36.0% | 598 |  |
| x0.85 | +0 pp | 30% | 601 | 580 | 18.6% | 36.0% | 596 |  |

## Robustness across 5 independent worlds

| policy | reliability mean (min - max) | losses mean | margin mean (min - max) | EBITDA Cr mean (P10 - P90) | seeds meeting reliability | seeds meeting margin |
|---|---|---|---|---|---|---|
| baseline | 78.7% (77.0% - 80.0%) | 9.4% | 11.0% (10.9% - 11.2%) | 289 (283 - 293) | 0% | 0% |
| ai | 90.8% (89.3% - 91.8%) | 7.5% | 20.7% (20.6% - 20.9%) | 629 (621 - 636) | 80% | 100% |
| ai_conservative | 87.6% (85.8% - 88.8%) | 7.5% | 19.2% (19.1% - 19.4%) | 564 (555 - 571) | 0% | 100% |

Each seed regenerates five years of weather, demand, prices and hub draws, and retrains the forecasters.
Fixed opex is recalibrated so that each world's baseline margin is 11%, and each world is simulated on every
3rd day of year 5.

## Assumptions

| Area | Assumption | Value |
|---|---|---|
| Network | Clusters / hubs | 5 metros x 24 hubs; capacity split evenly across a cluster's hubs |
| Network | Installed capacity | 1,200 MW (720 DC + 480 swap); deliverable 40% of nameplate |
| Network | Storage | 360 MWh stationary (0.5C = 180 MW) + 240 MWh swap packs |
| Network | Grid connection | 900 MW sanctioned, split by cluster share |
| Reserve | Uncommitted reserve | 5% of charger capacity (60 MW) and 30 MWh of storage, hard constraints |
| Storage | SoC window / efficiency | 15-92% x SoH; 95% one-way (90% round trip) |
| Storage | SoH in year 5 | stationary 0.882, packs 0.908 (2.4%/yr fade, heat-accelerated; packs refreshed annually) |
| Storage | Degradation cost | INR 2.20/kWh stationary discharge, INR 3.10/kWh pack-to-hub |
| Demand | Network demand (year 5) | 6,000 MWh/day, 8%/yr growth in history |
| Demand | Segments | retail 35% (INR 17.5), ride-hailing 40% (INR 14.8), logistics 25% (INR 12.6) |
| Demand | Flexible share | 10% / 20% / 60%; 70% of flex leaves the top-40% hours (AI) |
| Demand | Heat effect | +12-18% above 38 C (x cluster heat sensitivity 0.8-1.25) |
| Demand | Hub dispersion | lognormal hub shares sigma 0.7, raw draws capped at P99; capacity split evenly; 6% hub-hour noise |
| Weather | Day types (realised) | normal 57%, monsoon 19%, heatwave 12%, wind-lull/price spike 11% |
| RE | PV / wind physics | eta*A*G*[1-0.004(Tcell-25)], Tcell=T+25G/1000; wind cut-in 3.5, rated 12, cut-out 25 m/s |
| RE | Contract | take-or-pay INR 4.50/kWh, sized at 0.34 x demand (2,040 MWh/day) |
| Market | IEX DAM landed price | INR 4.2-4.6 solar hours, ~6 night, 9.5-10.2 evening; MCP cap 10 + 1.2 landed; +3%/C above 35 C; evening x1.4 heatwave, x1.6 wind-lull |
| Market | RTM / imbalance | buy at 1.35x DAM; surplus DAM energy resold at 0.8x |
| Market | Demand charge | INR 250/kVA-month on each cluster's monthly peak draw (PF 0.95) |
| Pricing | Band / ramp | +/-20% of the reference (previous-day average) tariff; INR 1.50/kWh per hour |
| Pricing | Elasticities | retail -0.45 (30% shifts hours), ride-hailing fleets -0.75 (80%), logistics -0.35 (60%) |
| Costs | Variable opex | INR 0.85/kWh served (0.90 on heatwave days); standby INR 0.20/kWh of readiness |
| Costs | Fixed opex | INR 767 Cr/yr, calibrated so baseline margin = 11% |
| Costs | AI | INR 0.05 Cr/day operating cost; INR 40 Cr build |
| Optimiser | Scenarios / VoLL | 10 scenarios per cluster-day from P10/P50/P90; VoLL INR 30/kWh |
| Losses | Conversion / distribution / idle | baseline 5.8 / 2.4 / 0.8%; AI 4.6 / 2.0 / 0.4% |
| Baseline | Rules | naive forecast, packs spread with 48% hub error, fixed battery 00-05 charge / 18-22 discharge, RE surplus curtailed, static tariffs, readiness = forecast x 1.05 |
| Conservative | Stress | model forecast errors x1.67, hub pack error 25%, re-routing 20% |

## Outputs

- `results/summary.csv`: KPIs per policy (baseline, ai, ai_conservative), plus a row for each weather type and
  each cluster. Also includes reserve compliance, tariff-band check, losses by component and cost breakdowns.
- `results/levers.csv`, `results/forecast_metrics.csv`, `results/bid_curve_example.csv`, `results/sensitivity.csv`,
  `results/scalability.csv`, `results/economics.csv`, `results/run_info.csv`.
- Charts: `1_kpi_vs_target`, `2_reliability_waterfall`, `3_margin_by_weather`, `4_heatwave_day_delhi`,
  `5_forecast_test_week`, `6_dam_bid_curve`, `7_scalability`, `8_margin_by_cluster`, `9_losses_by_component`.
- `data/hourly_dataset_5y.csv.gz`: the five-year hourly dataset (6.8 MB).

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
