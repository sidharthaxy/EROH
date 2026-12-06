"""End-to-end run: data -> forecasts -> simulation -> results, charts, README, zip.

Usage:  python run.py
"""
from __future__ import annotations

import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from typing import Dict, List

import numpy as np
import pandas as pd

import config as C
import data_gen
import demand
import forecasting
import plots
import procurement
import report
import scalability
import simulate as S

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
DATA = os.path.join(HERE, "data")
ZIP_LIMIT_MB = 20.0
QUICK = bool(os.environ.get("QUICK"))      # smoke-test mode: few days, 2 seeds


def _rows(res: S.Result, policy: C.Policy, fixed: float, scn: demand.Scenario) -> List[Dict]:
    """Summary rows: whole network, per weather type, per cluster."""
    rows = [{"scope": "policy", "policy": res.name, "weather": "all", "cluster": "all",
             **S.kpis(res, fixed, policy.ai_cost), **res.info}]
    for i, w in enumerate(C.WEATHER):
        m = scn.weather == i
        rows.append({"scope": "weather", "policy": res.name, "weather": w.name, "cluster": "all",
                     "share_of_cluster_days": float(m.mean()), **S.kpis(res, fixed, policy.ai_cost, m)})
    for c, cl in enumerate(C.CLUSTERS):
        m = np.zeros_like(scn.weather, dtype=bool)
        m[:, c] = True
        rows.append({"scope": "cluster", "policy": res.name, "weather": "all", "cluster": cl.name,
                     **S.kpis(res, fixed, policy.ai_cost, m)})
    return rows


def _typical_heatwave_day(scn: demand.Scenario, cluster: int = 0) -> int:
    """Delhi heatwave day whose demand is closest to the median heatwave day."""
    hw = [i for i, w in enumerate(C.WEATHER) if w.name == "heatwave"][0]
    days = np.where(scn.weather[:, cluster] == hw)[0]
    dem = scn.actual["demand"][days, cluster].sum(-1)
    return int(days[np.argmin(np.abs(dem - np.median(dem)))])


def main() -> None:
    """Run the full pipeline and write every output."""
    t_start = time.time()
    os.makedirs(RES, exist_ok=True)
    timings: Dict[str, float] = {}

    t = time.time()
    ds = data_gen.generate()
    size = data_gen.save(ds, os.path.join(DATA, "hourly_dataset_5y.csv.gz"))
    gen_stats = data_gen.summary(ds)
    timings["data_gen_s"] = time.time() - t
    print(f"[data] 5-year hourly dataset: {ds.temp.size:,} cluster-hours, {size / 1e6:.1f} MB gz "
          f"({timings['data_gen_s']:.0f}s)", flush=True)

    t = time.time()
    fc = forecasting.train_and_forecast(ds)
    fc.metrics.to_csv(os.path.join(RES, "forecast_metrics.csv"), index=False)
    timings["forecasting_s"] = time.time() - t
    print(f"[forecast] trained 9 quantile models ({timings['forecasting_s']:.0f}s)\n"
          + fc.metrics[["target", "model_mape_p50", "naive_mape_same_hour_last_week",
                        "p10_p90_coverage"]].round(3).to_string(index=False), flush=True)

    scn = demand.build_scenario(ds, fc)
    if QUICK:
        scn = demand.subset_scenario(scn, np.arange(0, C.DAYS, 20))
    results: Dict[str, S.Result] = {}
    policies: Dict[str, C.Policy] = {}
    t = time.time()
    with ProcessPoolExecutor(C.N_WORKERS) as ex:
        results["baseline"] = S.simulate(scn, C.BASELINE, ex)
        policies["baseline"] = C.BASELINE
        fixed = S.calibrate_fixed_opex(results["baseline"])

        # 1. strategic procurement sweep -> contract choice used by the AI policy
        t1 = time.time()
        sweep_df, choice = procurement.sweep(scn, fixed, ex, day_step=40 if QUICK else C.SWEEP_DAY_STEP)
        sweep_df.to_csv(os.path.join(RES, "procurement_sweep.csv"), index=False)
        timings["procurement_sweep_s"] = time.time() - t1
        print(f"[procurement] {len(sweep_df)} contract options x 2 price worlds -> {choice} "
              f"({timings['procurement_sweep_s']:.0f}s)", flush=True)
        steps, ai, cons, sens_pols = C.build_policies(choice)

        # 2. lever steps, AI and conservative AI on the full year
        for p in steps[1:] + [cons]:
            t1 = time.time()
            results[p.name] = S.simulate(scn, p, ex)
            policies[p.name] = p
            print(f"[sim] {p.name:24s} {time.time() - t1:5.1f}s", flush=True)
        results["ai"] = replace(results[steps[-1].name], name="ai")
        policies["ai"] = ai

        # 3. sensitivities on every 2nd day, against the AI policy on the same days
        sens_scn = demand.subset_scenario(scn, np.arange(0, scn.weather.shape[0],
                                                         20 if QUICK else C.SENS_DAY_STEP))
        raw = demand.build_scenario(ds, fc, winsor=False)
        raw_scn = demand.subset_scenario(raw, sens_scn.doys)
        sens_runs = [("Base AI (same days)", ai, sens_scn)]
        sens_runs += [(lab, p, sens_scn) for lab, p in sens_pols.items()]
        sens_runs += [("Raw hub draw, no P99 cap (baseline)", replace(C.BASELINE, name="baseline_rawhubs"), raw_scn),
                      ("Raw hub draw, no P99 cap", replace(ai, name="ai_rawhubs"), raw_scn)]
        sens_rows = []
        for label, p, sc in sens_runs:
            t1 = time.time()
            r = S.simulate(sc, p, ex)
            k_ = S.kpis(r, fixed, p.ai_cost)
            mc = min(S.kpis(r, fixed, p.ai_cost, np.broadcast_to(
                np.arange(len(C.CLUSTERS)) == c, sc.weather.shape))["ebitda_margin"]
                for c in range(len(C.CLUSTERS)))
            mw = min(S.kpis(r, fixed, p.ai_cost, sc.weather == j)["ebitda_margin"]
                     for j in range(len(C.WEATHER)) if (sc.weather == j).any())
            sens_rows.append({"case": label, "policy": p.name, **{m: k_[m] for m in report.SENS_COLS},
                              "min_cluster_margin": mc, "min_weather_margin": mw})
            print(f"[sens] {label:36s} {time.time() - t1:5.1f}s", flush=True)
        sens = pd.DataFrame(sens_rows)
        sens.to_csv(os.path.join(RES, "sensitivity.csv"), index=False)

        # 4. robustness: independent synthetic worlds (seeds)
        t1 = time.time()
        seed_rows = []
        for sd in (C.SEEDS[:2] if QUICK else C.SEEDS):
            ds_s = data_gen.generate(sd)
            fc_s = forecasting.train_and_forecast(ds_s, sd, fast=True)
            scn_s = demand.build_scenario(ds_s, fc_s, sd)
            base_full = S.simulate(scn_s, C.BASELINE, ex)
            fx_s = S.calibrate_fixed_opex(base_full)
            sub_s = demand.subset_scenario(scn_s, np.arange(0, C.DAYS, 30 if QUICK else C.SEED_DAY_STEP))
            for p in (C.BASELINE, ai, cons):
                k_ = S.kpis(S.simulate(sub_s, p, ex), fx_s, p.ai_cost)
                seed_rows.append({"seed": sd, "policy": p.name, "reliability": k_["reliability"],
                                  "losses": k_["losses"], "ebitda_margin": k_["ebitda_margin"],
                                  "ebitda_cr": k_["ebitda_cr"] * (C.DAYS / sub_s.weather.shape[0]),
                                  "forecast_mape": float(fc_s.metrics.set_index("target").loc["demand", "model_mape_p50"])})
            print(f"[seed] {sd:5d} done ({time.time() - t1:4.0f}s)", flush=True)
        seeds = pd.DataFrame(seed_rows)
        seeds.to_csv(os.path.join(RES, "seeds.csv"), index=False)
        timings["seeds_s"] = time.time() - t1
    timings["simulation_s"] = time.time() - t

    kp = {n: S.kpis(r, fixed, policies[n].ai_cost) for n, r in results.items()}
    seed_stats = report.seed_ranges(seeds)
    seed_stats.to_csv(os.path.join(RES, "seed_ranges.csv"), index=False)

    # ---- summary.csv ----
    rows: List[Dict] = []
    for n in ("baseline", "ai", "ai_conservative"):
        rows += _rows(results[n], policies[n], fixed, scn)
    summary = pd.DataFrame(rows)
    summary["meets_reliability"] = summary.reliability >= C.TARGET_RELIABILITY
    summary["meets_losses"] = summary.losses <= C.TARGET_LOSSES
    summary["meets_margin"] = summary.ebitda_margin > C.TARGET_MARGIN
    summary.to_csv(os.path.join(RES, "summary.csv"), index=False)

    # ---- levers.csv ----
    lev = []
    for p in steps:
        k_ = kp[p.name]
        lev.append({"step": p.name, "reliability": k_["reliability"], "losses": k_["losses"],
                    "ebitda_margin": k_["ebitda_margin"], "ebitda_cr": k_["ebitda_cr"],
                    "revenue_cr": k_["revenue_cr"], "power_cost_per_kwh": k_["power_cost_per_kwh"],
                    "re_wasted_pct": k_["re_wasted_pct"]})
    levers = pd.DataFrame(lev)
    for col in ("reliability", "losses", "ebitda_margin"):
        levers[f"delta_{col}"] = levers[col].diff().fillna(0.0)
    levers.to_csv(os.path.join(RES, "levers.csv"), index=False)

    # ---- bid curve ----
    heat_day = _typical_heatwave_day(scn)
    bc = S.example_bid_curve(scn, ai, heat_day, 0)
    curve = pd.DataFrame([{"cluster": C.CLUSTERS[0].name, "day_of_year": heat_day, "hour": h,
                           "step": j + 1, "price_inr_kwh": bc["price"][j, h],
                           "quantity_mwh": bc["quantity"][j, h]}
                          for h in range(C.HOURS) for j in range(3)])
    curve.to_csv(os.path.join(RES, "bid_curve_example.csv"), index=False)

    # ---- scalability + economics ----
    t = time.time()
    scal = scalability.time_optimiser(scn, ai, heat_day, repeats=1 if QUICK else 2)
    scal.to_csv(os.path.join(RES, "scalability.csv"), index=False)
    lin = scalability.linearity(scal)
    timings["scalability_s"] = time.time() - t
    up = seeds.pivot(index="seed", columns="policy", values="ebitda_cr")
    p10 = {n: float(np.percentile(up[n] - up["baseline"], 10)) for n in ("ai", "ai_conservative")}
    econ = scalability.economics({n: kp[n]["ebitda_cr"] for n in ("baseline", "ai", "ai_conservative")}, p10)
    econ.to_csv(os.path.join(RES, "economics.csv"), index=False)

    # ---- charts ----
    week = max(0, min(int(scn.doys[heat_day]) - 3, C.DAYS - 7))
    charts = plots.all_charts(summary, levers, results["ai"].hourly, heat_day, fc, week, curve,
                              scal, RES, seeds=seeds, sweep=sweep_df)

    timings["total_s"] = time.time() - t_start
    run_info = {"fixed_opex_cr": fixed, "dataset_mb": size / 1e6, "heatwave_example_day": heat_day,
                **timings, **{f"linearity_r2_{s}scen": v for s, v in lin.items()},
                **gen_stats, **{f"procurement_{k_}": v for k_, v in choice.items()}}
    pd.Series(run_info).to_csv(os.path.join(RES, "run_info.csv"), header=["value"])

    report.write_readme(os.path.join(HERE, "README.md"), summary, levers, fc.metrics, sens,
                        scal, econ, lin, run_info, kp, seed_stats, sweep_df, choice)

    # ---- zip ----
    zpath = os.path.join(os.path.dirname(HERE), "ev_energy_sim.zip")
    include_data = size / 1e6 <= ZIP_LIMIT_MB
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(os.listdir(HERE)):
            if f.endswith(".py") or f in ("README.md", "requirements.txt"):
                z.write(os.path.join(HERE, f), os.path.join("ev_energy_sim", f))
        for f in sorted(os.listdir(RES)):
            z.write(os.path.join(RES, f), os.path.join("ev_energy_sim", "results", f))
        if include_data:
            z.write(os.path.join(DATA, "hourly_dataset_5y.csv.gz"),
                    os.path.join("ev_energy_sim", "data", "hourly_dataset_5y.csv.gz"))

    # ---- print ----
    print("\n" + report.headline_text(kp, seed_stats))
    print(f"\nCharts: {len(charts)} PNGs in results/   Zip: {zpath} "
          f"({os.path.getsize(zpath) / 1e6:.1f} MB, raw data {'included' if include_data else 'excluded'})")
    print(f"Total runtime {timings['total_s']:.0f}s")


if __name__ == "__main__":
    main()
