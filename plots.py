"""Static PNG charts (150 dpi). Each title states the finding.

Colours follow a fixed policy order (baseline neutral grey, AI blue,
conservative orange); targets are dark dashed reference lines; there are no
dual axes - series with different units go in separate panels.
"""
from __future__ import annotations

import os
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]
POLICY_COLOR = {"baseline": "#9a9893", "ai": SERIES[0], "ai_conservative": SERIES[1]}
POLICY_LABEL = {"baseline": "Baseline", "ai": "AI", "ai_conservative": "AI conservative"}
DPI = 150

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def _pct_axis(axis) -> None:
    axis.set_major_formatter(lambda v, _: f"{v:g}%")


def _save(fig: plt.Figure, out: str, name: str) -> str:
    path = os.path.join(out, name)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _target(ax: plt.Axes, y: float, label: str) -> None:
    ax.axhline(y, color=INK, ls="--", lw=1.0)
    ax.annotate(label, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(-2, 3),
                textcoords="offset points", ha="right", va="bottom", fontsize=8, color=INK)


def kpi_bars(summary: pd.DataFrame, out: str) -> str:
    """Reliability, losses and margin: baseline vs AI vs conservative vs target."""
    pols = ["baseline", "ai", "ai_conservative"]
    s = summary.set_index("policy").loc[pols]
    specs = [("reliability", "Reliability (dashed: target 89.7%)", C.TARGET_RELIABILITY, ""),
             ("losses", "Losses (dashed: target 8%)", C.TARGET_LOSSES, ""),
             ("ebitda_margin", "EBITDA margin (dashed: floor 12%)", C.TARGET_MARGIN, "")]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, (col, title, tgt, tl) in zip(axes, specs):
        vals = s[col].to_numpy() * 100
        bars = ax.bar([POLICY_LABEL[p] for p in pols], vals, color=[POLICY_COLOR[p] for p in pols],
                      width=0.6, edgecolor="white", linewidth=2)
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.1f}%", (b.get_x() + b.get_width() / 2, v), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color=INK)
        ax.axhline(tgt * 100, color=INK, ls="--", lw=1.0)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, max(vals.max(), tgt * 100) * 1.18)
        _pct_axis(ax.yaxis)
    a, b = s.loc["ai"], s.loc["baseline"]
    fig.suptitle(f"AI lifts reliability {b.reliability:.1%} -> {a.reliability:.1%}, cuts losses "
                 f"{b.losses:.1%} -> {a.losses:.1%}, margin {b.ebitda_margin:.1%} -> "
                 f"{a.ebitda_margin:.1%}", x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "1_kpi_vs_target.png")


def reliability_waterfall(levers: pd.DataFrame, out: str) -> str:
    """Reliability contribution of each AI lever, added one at a time."""
    r = levers["reliability"].to_numpy() * 100
    names = list(levers["step"])
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(0, r[0], color=POLICY_COLOR["baseline"], width=0.6)
    ax.annotate(f"{r[0]:.1f}%", (0, r[0]), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=8)
    for i in range(1, len(r)):
        d = r[i] - r[i - 1]
        ax.bar(i, d, bottom=r[i - 1], width=0.6, color=SERIES[0] if d >= 0 else SERIES[1],
               edgecolor="white", linewidth=2)
        ax.annotate(f"{d:+.1f}", (i, max(r[i], r[i - 1])), xytext=(0, 3),
                    textcoords="offset points", ha="center", fontsize=8)
    n = len(r)
    ax.bar(n, r[-1], color=SERIES[0], width=0.6)
    ax.annotate(f"{r[-1]:.1f}%", (n, r[-1]), xytext=(0, 3), textcoords="offset points",
                ha="center", fontsize=8, fontweight="bold")
    _target(ax, C.TARGET_RELIABILITY * 100, "target 89.7%")
    ax.set_xticks(range(n + 1), [names[0]] + [x.replace("+ ", "+") for x in names[1:]] + ["AI total"],
                  rotation=25, ha="right")
    ax.set_ylim(min(r) - 8, max(r.max(), 89.7) + 4)
    _pct_axis(ax.yaxis)
    big = int(np.argmax(np.diff(r))) + 1
    ax.set_title(f"Reliability {r[0]:.1f}% -> {r[-1]:.1f}%: the largest gains come from "
                 f"{names[big].replace('+ ', '')} and hub routing", loc="left")
    fig.tight_layout()
    return _save(fig, out, "2_reliability_waterfall.png")


def _grouped(ax: plt.Axes, cats: Sequence[str], data: Dict[str, Sequence[float]]) -> None:
    w = 0.8 / len(data)
    x = np.arange(len(cats))
    for i, (pol, vals) in enumerate(data.items()):
        vals = np.asarray(vals) * 100
        bars = ax.bar(x + (i - (len(data) - 1) / 2) * w, vals, width=w * 0.92,
                      color=POLICY_COLOR[pol], label=POLICY_LABEL[pol])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, max(v, 0)), xytext=(0, 2),
                        textcoords="offset points", ha="center", fontsize=7, color=INK2)
    ax.set_xticks(x, cats)
    _pct_axis(ax.yaxis)
    ax.axhline(0, color=INK2, lw=0.8)


def margin_by_group(summary: pd.DataFrame, scope: str, col: str, out: str, fname: str,
                    what: str) -> str:
    """EBITDA margin by weather type or cluster with the 12% floor."""
    sub = summary[summary["scope"] == scope]
    cats = list(dict.fromkeys(sub[col]))
    data = {p: [float(sub[(sub.policy == p) & (sub[col] == c_)].ebitda_margin.iloc[0]) for c_ in cats]
            for p in ("baseline", "ai", "ai_conservative")}
    fig, ax = plt.subplots(figsize=(9, 3.8))
    _grouped(ax, [c_.replace("_", " ") for c_ in cats], data)
    _target(ax, C.TARGET_MARGIN * 100, "12% floor")
    ai_min = min(data["ai"])
    cons_min = min(data["ai_conservative"])
    n_ok = sum(v > C.TARGET_MARGIN for v in data["ai"])
    lead = (f"AI clears the 12% EBITDA floor in every {what}" if n_ok == len(cats) else
            f"AI clears the 12% EBITDA floor in {n_ok} of {len(cats)} {what}s")
    ax.set_title(f"{lead} (lowest: AI {ai_min:.1%}, conservative {cons_min:.1%})", loc="left")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.12), ncol=3)
    fig.tight_layout()
    return _save(fig, out, fname)


def heatwave_day(hourly: Dict[str, np.ndarray], day: int, cluster: int, out: str) -> str:
    """Typical Delhi NCR heatwave day under the AI policy (stacked panels, shared hour axis)."""
    h = np.arange(C.HOURS)
    g = {k_: v[day, cluster] for k_, v in hourly.items()}
    fig, axes = plt.subplots(3, 1, figsize=(9, 7.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1, 1.2]})
    ax = axes[0]
    for key, lab, col in (("demand", "Forecast demand", INK2), ("served", "Energy delivered", SERIES[0]),
                          ("re_gen", "RE available", SERIES[2]), ("grid", "Grid buy (DAM + RTM)", SERIES[1])):
        ax.plot(h, g[key], lw=2, color=col, label=lab, ls="--" if key == "demand" else "-")
    ax.set_ylabel("MWh per hour")
    ax.legend(ncol=4, loc="upper left", fontsize=8)
    ax.set_ylim(0, max(g["demand"].max(), g["grid"].max(), g["re_gen"].max()) * 1.25)
    axes[1].plot(np.arange(C.HOURS + 1), g["soc"], lw=2, color=SERIES[6])
    axes[1].set_ylabel("Battery SoC\nMWh")
    axes[2].plot(h, g["price"], lw=2, color=SERIES[3], label="IEX landed price")
    axes[2].plot(h, g["cust_price"], lw=2, color=SERIES[0], label="Customer price (avg)")
    axes[2].set_ylabel("INR / kWh")
    axes[2].legend(ncol=2, loc="upper left", fontsize=8)
    axes[2].set_xticks(range(0, 24, 2))
    axes[2].set_xlabel("Hour of day")
    rel = g["served"].sum() / g["demand"].sum()
    evening = slice(18, 23)
    fig.suptitle(f"Delhi NCR heatwave day: battery charges on midday solar and discharges into the "
                 f"INR {g['price'][evening].max():.1f} evening peak; {rel:.0%} of demand served",
                 x=0.01, ha="left", fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "4_heatwave_day_delhi.png")


def forecast_week(fc, cluster: int, start_day: int, out: str) -> str:
    """One test week: actual, P50, P10-P90 band and naive forecast for three targets."""
    sl = slice(start_day, start_day + 7)
    fig, axes = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
    labels = {"demand": "Cluster demand (MWh/h)", "re": "RE output (MWh/h)", "price": "IEX price (INR/kWh)"}
    m = fc.metrics.set_index("target")
    for ax, tgt in zip(axes, ("demand", "re", "price")):
        q = fc.quantiles[tgt][:, sl, cluster].reshape(3, -1)
        a = fc.actual[tgt][sl, cluster].ravel()
        nv = fc.naive[tgt][sl, cluster].ravel()
        x = np.arange(a.size)
        ax.fill_between(x, q[0], q[2], color=SERIES[0], alpha=0.18, lw=0, label="P10-P90")
        ax.plot(x, q[1], color=SERIES[0], lw=1.6, label="Model P50")
        ax.plot(x, nv, color=INK2, lw=1.0, ls=":", label="Naive (same hour last week)")
        ax.plot(x, a, color=INK, lw=1.0, label="Actual")
        ax.set_ylabel(labels[tgt])
        r = m.loc[tgt]
        ax.set_title(f"{tgt.upper() if tgt == 're' else tgt.capitalize()}: MAPE {r.model_mape_p50:.1%} vs "
                     f"naive {r.naive_mape_same_hour_last_week:.1%}, P10-P90 coverage {r.p10_p90_coverage:.0%}",
                     loc="left", fontsize=9)
    axes[0].legend(ncol=4, loc="upper left", fontsize=8, bbox_to_anchor=(0, 1.32))
    axes[2].set_xticks(range(0, 7 * 24 + 1, 24), [f"day {i + 1}" for i in range(8)])
    fig.suptitle(f"{C.CLUSTERS[cluster].name}, test-year week: the quantile model cuts error vs the naive "
                 f"forecast by {m.loc['demand'].mape_improvement_pct:.0%} (demand), "
                 f"{m.loc['re'].mape_improvement_pct:.0%} (RE), {m.loc['price'].mape_improvement_pct:.0%} (price)",
                 x=0.01, ha="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "5_forecast_test_week.png")


def bid_curve_chart(curve: pd.DataFrame, out: str, hours: Sequence[int] = (1, 5, 13, 19)) -> str:
    """Stepwise DAM buy curves, one panel per hour (quantity falls as price rises)."""
    fig, axes = plt.subplots(1, len(hours), figsize=(11, 3.4), sharey=True)
    pmax = curve.price_inr_kwh.max() * 1.08
    qmax = curve.quantity_mwh.max() * 1.1
    for ax, hr in zip(axes, hours):
        g = curve[curve.hour == hr].sort_values("price_inr_kwh")
        p, q = g.price_inr_kwh.to_numpy(), g.quantity_mwh.to_numpy()
        xs = [q[0], q[0]]
        ys = [0.0, p[0]]
        for j in range(1, len(p)):
            xs += [q[j], q[j]]
            ys += [p[j - 1], p[j]]
        xs.append(q[-1])
        ys.append(pmax)
        ax.plot(xs, ys, lw=2, color=SERIES[0])
        ax.plot(q, p, "o", ms=6, color=SERIES[0], mec="white", mew=1.5)
        ax.set_title(f"{hr:02d}:00", loc="left")
        ax.set_xlim(-2, qmax)
        ax.set_ylim(0, pmax)
        ax.set_xlabel("DAM buy (MWh)")
    axes[0].set_ylabel("Bid price (INR/kWh)")
    fig.suptitle(f"{curve.cluster.iloc[0]} heatwave-day DAM bids: night and solar hours buy more when "
                 "cheap; evening bids are flat at the peak-charge cap", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "6_dam_bid_curve.png")


def scalability_chart(df: pd.DataFrame, out: str) -> str:
    """Re-solve time vs cluster count for each scenario count (log scale)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (s, g) in enumerate(df.groupby("scenarios")):
        ax.plot(g.clusters, g.seconds_per_cycle, marker="o", ms=6, lw=2, color=SERIES[i],
                label=f"{s} scenario{'s' if s > 1 else ''}")
        last = g.iloc[-1]
        ax.annotate(f"{last.seconds_per_cycle:.1f}s", (last.clusters, last.seconds_per_cycle),
                    xytext=(5, 0), textcoords="offset points", fontsize=8, va="center")
    ax.set_yscale("log")
    ax.set_xlabel("Clusters")
    ax.set_ylabel("Seconds per re-solve cycle (1 core)")
    ax.legend(loc="upper left")
    row = df[(df.clusters == 5) & (df.scenarios == 50)].iloc[0]
    ax.set_title(f"Solve time grows ~linearly; 5 clusters x 50 scenarios takes {row.seconds_per_cycle:.1f}s "
                 f"({row.share_of_hourly_cycle:.2%} of the hourly cycle)", loc="left")
    fig.tight_layout()
    return _save(fig, out, "7_scalability.png")


def losses_chart(summary: pd.DataFrame, out: str) -> str:
    """Stacked loss components by policy."""
    pols = ["baseline", "ai", "ai_conservative"]
    s = summary[summary.scope == "policy"].set_index("policy").loc[pols]
    comps = [("loss_conversion_pct", "Charger conversion"), ("loss_distribution_pct", "Distribution"),
             ("loss_idle_pct", "Idle / pack self-discharge"), ("loss_storage_pct", "Battery round trip"),
             ("loss_other_pct", "Inventory change / other")]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    left = np.zeros(len(pols))
    for i, (col, lab) in enumerate(comps):
        v = s[col].to_numpy() * 100
        ax.barh([POLICY_LABEL[p] for p in pols], v, left=left, color=SERIES[i], label=lab,
                edgecolor="white", linewidth=2, height=0.6)
        left += v
    for y, tot in enumerate(left):
        ax.annotate(f"{tot:.1f}%", (tot, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8)
    ax.axvline(C.TARGET_LOSSES * 100, color=INK, ls="--", lw=1)
    ax.invert_yaxis()
    _pct_axis(ax.xaxis)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.18), fontsize=8)
    ax.set_title("Losses fall below the 8% target mainly through conversion and idle-loss "
                 "reductions", loc="left")
    fig.tight_layout()
    return _save(fig, out, "9_losses_by_component.png")


def seed_chart(seeds: pd.DataFrame, out: str) -> str:
    """Each seed's reliability and margin per policy, with the targets."""
    pols = ["baseline", "ai", "ai_conservative"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (col, tgt, title) in zip(axes, (("reliability", C.TARGET_RELIABILITY, "Reliability"),
                                            ("ebitda_margin", C.TARGET_MARGIN, "EBITDA margin"))):
        for i, p in enumerate(pols):
            v = seeds[seeds.policy == p][col].to_numpy() * 100
            ax.plot([i] * len(v), v, "o", ms=8, color=POLICY_COLOR[p], mec="white", mew=1.5, alpha=0.9)
            ax.hlines(v.mean(), i - 0.25, i + 0.25, color=INK, lw=1.5)
        ax.axhline(tgt * 100, color=INK, ls="--", lw=1)
        ax.set_xticks(range(3), [POLICY_LABEL[p] for p in pols])
        ax.set_xlim(-0.6, 2.6)
        _pct_axis(ax.yaxis)
        ax.set_title(f"{title} (dashed: target; bar: mean)", loc="left")
    ai = seeds[seeds.policy == "ai"]
    fig.suptitle(f"Across {seeds.seed.nunique()} independent worlds AI reliability ranges "
                 f"{ai.reliability.min():.1%}-{ai.reliability.max():.1%} and margin "
                 f"{ai.ebitda_margin.min():.1%}-{ai.ebitda_margin.max():.1%}", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, out, "10_seed_ranges.png")


def sweep_chart(sweep: pd.DataFrame, out: str) -> str:
    """Contract options: central vs IEX +30% EBITDA, chosen option highlighted."""
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for i, bs in enumerate(sorted(sweep.block_share.unique())):
        g = sweep[sweep.block_share == bs]
        ax.plot(g.base_ebitda_cr, g.stress_ebitda_cr, "o", ms=8, color=SERIES[i], mec="white", mew=1.5,
                label=f"forward block {bs:.0%} of avg demand")
    best = sweep[sweep.chosen].iloc[0]
    ax.plot(best.base_ebitda_cr, best.stress_ebitda_cr, "o", ms=15, mfc="none", mec=INK, mew=1.5)
    ax.annotate(f"chosen: RE x{best.re_mult:.2f}, wind +{best.wind_shift:.0%}", (best.base_ebitda_cr,
                best.stress_ebitda_cr), xytext=(8, -14), textcoords="offset points", fontsize=8)
    ax.set_xlabel("EBITDA, central prices (INR Cr/yr)")
    ax.set_ylabel("EBITDA, IEX +30% (INR Cr/yr)")
    ax.legend(loc="upper left", fontsize=8)
    blk = "with" if best.block_share > 0 else "without"
    ax.set_title(f"Procurement mix: best risk-adjusted option is RE x{best.re_mult:.2f}, wind "
                 f"+{best.wind_shift:.0%}, {blk} an evening forward block", loc="left")
    fig.tight_layout()
    return _save(fig, out, "11_procurement_frontier.png")


def all_charts(summary: pd.DataFrame, levers: pd.DataFrame, ai_hourly: Dict[str, np.ndarray],
               heat_day: int, fc, fc_week_start: int, curve: pd.DataFrame,
               scal: pd.DataFrame, out: str, seeds: pd.DataFrame = None,
               sweep: pd.DataFrame = None) -> List[str]:
    """Render every chart; return the file paths."""
    pol = summary[summary.scope == "policy"]
    paths = [
        kpi_bars(pol, out),
        reliability_waterfall(levers, out),
        margin_by_group(summary, "weather", "weather", out, "3_margin_by_weather.png", "weather type"),
        heatwave_day(ai_hourly, heat_day, 0, out),
        forecast_week(fc, 0, fc_week_start, out),
        bid_curve_chart(curve, out),
        scalability_chart(scal, out),
        margin_by_group(summary, "cluster", "cluster", out, "8_margin_by_cluster.png", "cluster"),
        losses_chart(summary, out),
    ]
    if seeds is not None:
        paths.append(seed_chart(seeds, out))
    if sweep is not None:
        paths.append(sweep_chart(sweep, out))
    return paths
