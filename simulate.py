"""Hourly hub-level simulation of one operating policy on the year-5 scenario.

Pipeline (all days and clusters vectorised except the per cluster-day
optimiser, which runs in worker processes):

1. Day-ahead forecasts: naive (same hour last week) or the trained quantile
   model, optionally with errors inflated (conservative case).
2. Time shifting: a share of flexible energy leaves the top-40% forecast hours
   and is placed into hours the customer's own hub can absorb (heuristic
   valley filling, or by the optimiser).
3. Dispatch + pricing:
   * fixed: baseline battery rule, readiness = forecast x 1.05, DAM purchase =
     forecast net load - forecast RE, static tariffs;
   * stochastic: two-stage LP over 10 sampled scenarios; with price
     optimisation the LP <-> pricing loop iterates up to 3 times.
4. Hub service: DC readiness and pack stock from the plan; hubs limited to
   40% of nameplate less the 5% reserve; packs positioned across hubs from a
   noisy hub forecast; a share of overflow re-routed.
5. Settlement: actual load met from RE first, then grid; deviations from the
   DAM purchase settle at 1.35x (short) or 0.8x (long); monthly peak demand
   charge; real-time pack top-ups keep the pack floor and reserve intact.
"""
from __future__ import annotations

from concurrent.futures import Executor
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

import config as C
from data_gen import MONTH_OF_DOY
from demand import Scenario, sigma_for_mape
from dispatch import (ETA, GDAM_MULT, PEAK_RATE, TOD, bid_curve, fixed_schedule, sample_scenarios,
                      solve_two_stage, storage_limits)
from pricing import TARIFF, pass_through

SHARES = np.array([cl.share for cl in C.CLUSTERS])
SWAP_FRAC = np.array([s.swap_share for s in C.SEGMENTS])
FLEX_FRAC = np.array([s.flexible for s in C.SEGMENTS])
TO_CR = 1e3 / C.CRORE           # MWh x INR/kWh -> INR crore
BIG = 1e12


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Element-wise a / b with 0 where b == 0."""
    a, b = np.broadcast_arrays(np.asarray(a, float), np.asarray(b, float))
    return np.divide(a, b, out=np.zeros(a.shape), where=b > 1e-12)


def _top_hours(x: np.ndarray, n: int) -> np.ndarray:
    """Boolean mask of the n largest hours along the last axis."""
    idx = np.argsort(-x, axis=-1, kind="stable")[..., :n]
    mask = np.zeros(x.shape, dtype=bool)
    np.put_along_axis(mask, idx, True, axis=-1)
    return mask


def servable_placement(room: np.ndarray, pshare: np.ndarray, tol: float) -> np.ndarray:
    """Largest flexible energy per hour that the hubs can absorb.

    Energy x placed in an hour lands on hub h in proportion to its pool share
    p_h, creating overflow sum_h max(0, x p_h - room_h). Returns, per hour, the
    largest breakpoint x with overflow <= tol * x (conservative).

    Args:
        room: spare hub capacity per hour (..., h, t).
        pshare: pool share of each hub (..., h), sums to 1 over h.
        tol: tolerated overflow as a share of the placed energy.
    """
    r = np.moveaxis(room, -1, -2)                                   # (..., t, h)
    p = pshare[..., None, :]
    bp = np.where(p > 0, _safe_div(r, np.broadcast_to(p, r.shape)), 0.0)
    ov = np.maximum(0.0, bp[..., :, None] * p[..., None, :] - r[..., None, :]).sum(-1)
    return np.where(ov <= tol * bp + 1e-9, bp, 0.0).max(-1)


@dataclass
class HubOutcome:
    """Cluster-hour results of the hub service model (all MWh)."""

    served_seg: np.ndarray       # (d, c, t, s) served at the customer's own hub
    rer_seg: np.ndarray          # (d, c, t, s) re-routed and served elsewhere
    dc: np.ndarray               # (d, c, t) DC energy served (incl. re-routed)
    swap: np.ndarray             # (d, c, t) swap energy served
    readiness_short: np.ndarray  # (d, c, t)
    overflow: np.ndarray         # (d, c, t) capacity + pack overflow before routing


def hub_model(dem: np.ndarray, ready_dc: np.ndarray, ready_sw: np.ndarray, alloc: np.ndarray,
              cap_dc: np.ndarray, cap_sw: np.ndarray, reroute: float) -> HubOutcome:
    """Serve hub-hour demand subject to readiness, capacity and pack limits.

    Args:
        dem: demand (d, c, h, t, s).
        ready_dc: DC readiness per cluster-hour (d, c, t), MWh of demand.
        ready_sw: charged pack stock per cluster-hour (d, c, t), MWh of demand.
        alloc: share of the cluster's packs positioned at each hub (d, c, h).
        cap_dc, cap_sw: effective hub capacity per hour net of reserve (c, h).
        reroute: share of overflow that can be re-routed within the cluster.
    """
    dc_s = dem * (1.0 - SWAP_FRAC)
    sw_s = dem * SWAP_FRAC
    dcd, swd = dc_s.sum(-1), sw_s.sum(-1)
    dcd_cl = dcd.sum(2)
    rr = np.where(dcd_cl > 0, np.minimum(1.0, _safe_div(ready_dc, dcd_cl)), 1.0)
    dc_ready = dcd * rr[:, :, None, :]
    dc_srv = np.minimum(dc_ready, cap_dc[None, :, :, None])
    supply = alloc[:, :, :, None] * ready_sw[:, :, None, :]
    sw_cap = np.minimum(cap_sw[None, :, :, None], supply)
    sw_srv = np.minimum(swd, sw_cap)
    f_dc, f_sw = _safe_div(dc_srv, dcd), _safe_div(sw_srv, swd)
    served_seg = (dc_s * f_dc[..., None] + sw_s * f_sw[..., None]).sum(2)
    ov_seg = (dc_s * (rr[:, :, None, :] - f_dc)[..., None]
              + sw_s * (1.0 - f_sw)[..., None]).sum(2)
    overflow = ov_seg.sum(-1)
    spare = ((cap_dc[None, :, :, None] - dc_srv) + (sw_cap - sw_srv)).sum(2)
    rer = np.minimum(reroute * overflow, spare)
    rer_seg = ov_seg * _safe_div(rer, overflow)[..., None]
    return HubOutcome(served_seg, rer_seg, dc_srv.sum(2) + rer, sw_srv.sum(2),
                      dcd_cl * (1.0 - rr), overflow)


# --------------------------------------------------------------------------
# Per cluster-day optimiser (runs in worker processes)
# --------------------------------------------------------------------------
def service_ratios(it: Dict, D: np.ndarray) -> tuple:
    """Cluster DC/swap forecast demand and the share hubs can serve (capacity, packs, routing)."""
    dem_dc = (D * (1 - SWAP_FRAC)).sum(axis=(0, 2))
    dem_sw = (D * SWAP_FRAC).sum(axis=(0, 2))
    pot = hub_model(D[None, None], np.full((1, 1, C.HOURS), BIG),
                    dem_sw[None, None] * (1 + C.PACK_BUFFER), it["alloc"][None, None],
                    it["cap_dc"][None], it["cap_sw"][None], it["reroute"])
    sig_dc = np.clip(_safe_div(pot.dc[0, 0], dem_dc), 0, 1)
    sig_sw = np.clip(_safe_div(pot.swap[0, 0], dem_sw), 0, 1)
    return dem_dc, dem_sw, sig_dc, sig_sw


def plan_cluster_day(it: Dict) -> Dict:
    """Two-stage stochastic dispatch + pricing LP for one cluster-day (single solve)."""
    D0 = it["dfc_base"]                                  # (h, t, s) forecast base demand
    _, _, sig_dc, sig_sw = service_ratios(it, D0)
    rng = np.random.default_rng(it["seed"])
    n = it["n_scen"]
    ratio = sample_scenarios(it["dq"], n, rng)
    re_s = sample_scenarios(it["re_q"], n, rng)
    px_s = sample_scenarios(it["price_q"], n, rng)
    plan = solve_two_stage(D0.sum(0), ratio, sig_dc, sig_sw, re_s, px_s, it["pool"],
                           it["flex_cap"], it["lim"], it["k"], voll=it["voll"],
                           pricing=it["pricing"] != "static", elasticity_scale=it["elast"],
                           anchor=it["anchor"], block=it["block"], block_price=it["block_price"])
    return {"ok": plan.ok, "plan": plan}


def _solve_chunk(items: List[Dict]) -> List[Dict]:
    return [plan_cluster_day(it) for it in items]


# --------------------------------------------------------------------------
# Policy simulation
# --------------------------------------------------------------------------
@dataclass
class Result:
    """Outputs of one policy run."""

    name: str
    daily: Dict[str, np.ndarray]        # (d, c) aggregates
    hourly: Dict[str, np.ndarray]       # (d, c, t) or (d, c, 25) series
    info: Dict[str, float] = field(default_factory=dict)


def _forecast(scn: Scenario, target: str, policy: C.Policy) -> np.ndarray:
    """Policy forecast quantiles (3, d, c, t); naive forecasts give a degenerate band."""
    act = scn.actual[target]
    if policy.forecast == "naive":
        return np.stack([scn.naive[target]] * 3)
    return act[None] + (scn.quant[target] - act[None]) * policy.error_scale


def prepare(scn: Scenario, policy: C.Policy) -> Dict:
    """Forecasts, pack positioning, storage limits and time shifting (steps 1-2)."""
    nd, nc, nh, nt, ns = scn.demand.shape
    D = scn.demand
    k = 1.0 / (1.0 - policy.loss_rate)
    cap_dc = (C.EFFECTIVE_HUB_CAPACITY * (1 - C.RESERVE_SHARE) * C.DC_MW
              * SHARES[:, None] * scn.cap_share)
    cap_sw = (C.EFFECTIVE_HUB_CAPACITY * (1 - C.RESERVE_SHARE) * C.SWAP_MW
              * SHARES[:, None] * scn.cap_share)
    cap_cl = cap_dc.sum(1) + cap_sw.sum(1)

    # 1. forecasts
    dq = _forecast(scn, "demand", policy)
    fac = np.clip(_safe_div(dq[1], scn.actual["demand"]), 0.3, 3.0)
    # procurement mix: resize the RE contract and shift it towards wind
    fw0 = 1.0 - np.array([cl.solar_share for cl in C.CLUSTERS])[None, :, None]
    fw1 = np.clip(fw0 + policy.wind_shift, 0.0, 1.0)
    re_new = policy.re_mult * ((1 - fw1) / (1 - fw0) * scn.solar + fw1 / fw0 * scn.wind)
    re_old = scn.solar + scn.wind
    re_factor = np.where(re_old > 1e-6, _safe_div(re_new, re_old), policy.re_mult)
    re_act = re_new
    re_q = np.clip(_forecast(scn, "re", policy), 0, None) * re_factor[None]
    px_q = _forecast(scn, "price", policy) * policy.price_scale
    block = np.zeros((nc, nt))
    block[:, list(C.FORWARD_HOURS)] = (policy.block_share * C.DAILY_DEMAND_MWH / 24.0 * SHARES)[:, None]
    load_fc = k * dq[1]
    anchor = np.array([[TARIFF * (1 + pass_through(
        load_fc[d, c], re_q[1, d, c], block[c], C.DISCOM_CAP_SHARE * C.GRID_SANCTIONED_MW * SHARES[c],
        TOD, px_q[1, d, c], scn.price_ref[c], dq[1, d, c].sum(), policy.pass_through))
        for c in range(nc)] for d in range(nd)])                             # (d, c, s)

    sig = sigma_for_mape(policy.hub_swap_error)
    alloc = scn.hub_share[None] * np.exp(sig * scn.alloc_z - sig ** 2 / 2)
    alloc /= alloc.sum(2, keepdims=True)
    lims = [[storage_limits(SHARES[c], scn.soh_stat[d, c], scn.soh_pack[d, c])
             for c in range(nc)] for d in range(nd)]

    # 2. time shifting
    n_top = int(round(C.TOP_HOUR_FRACTION * nt))
    top = _top_hours(D.sum(axis=(2, 4)) * fac, n_top)
    pool_full = policy.time_shift * FLEX_FRAC * D * top[:, :, None, :, None]
    base_fc_full = (D - pool_full).sum(axis=(2, 4)) * fac
    headroom = np.maximum(0.0, C.PLACEMENT_UTILISATION * cap_cl[None, :, None] - base_fc_full)
    if policy.time_shift > 0:
        base_hub_fc = (D - pool_full).sum(-1) * fac[:, :, None, :]
        room = np.maximum(0.0, C.PLACEMENT_UTILISATION * (cap_dc + cap_sw)[None, :, :, None]
                          - base_hub_fc)
        ph = pool_full.sum(axis=(3, 4))
        ph = _safe_div(ph, ph.sum(-1, keepdims=True))
        for c in range(nc):
            headroom[:, c] = np.minimum(headroom[:, c], servable_placement(
                room[:, c], ph[:, c], C.FLEX_OVERFLOW_TOL))
    headroom *= ~top
    pool_fc_full = (pool_full.sum(axis=(2, 4)) * fac).sum(-1)
    scale = np.where(pool_fc_full > 0,
                     np.minimum(1.0, _safe_div(0.95 * headroom.sum(-1), pool_fc_full)), 0.0)
    pool = pool_full * scale[:, :, None, None, None]
    D_base = D - pool
    pool_hs = pool.sum(axis=3)                                       # (d, c, h, s)
    pool_fc = pool_fc_full * scale
    weights = _safe_div(headroom, headroom.sum(-1, keepdims=True))
    return dict(k=k, cap_dc=cap_dc, cap_sw=cap_sw, dq=dq, fac=fac, re_q=re_q, px_q=px_q,
                re_act=re_act, block=block, anchor=anchor, fwd_price=scn.fwd_price,
                alloc=alloc, lims=lims, top=top, D_base=D_base, pool_hs=pool_hs,
                pool_fc=pool_fc, headroom=headroom, weights=weights)


def cluster_day_item(P: Dict, policy: C.Policy, d: int, c: int) -> Dict:
    """Inputs of the per cluster-day optimiser (picklable)."""
    k = P["k"]
    p50 = np.maximum(P["dq"][1, d, c], 1e-9)
    return dict(
        d=d, c=c, dfc_base=P["D_base"][d, c] * P["fac"][d, c][None, :, None],
        pool=k * P["pool_fc"][d, c], flex_cap=k * P["headroom"][d, c], alloc=P["alloc"][d, c],
        cap_dc=P["cap_dc"][c], cap_sw=P["cap_sw"][c], reroute=policy.reroute,
        dq=P["dq"][:, d, c] / p50, re_q=P["re_q"][:, d, c], price_q=P["px_q"][:, d, c],
        lim=P["lims"][d][c], k=k, n_scen=policy.n_scenarios, voll=policy.voll,
        pricing=policy.pricing, elast=policy.elasticity_scale, seed=[C.SEED, d, c, 99],
        anchor=P["anchor"][d, c], block=P["block"][c], block_price=P["fwd_price"][c])


def simulate(scn: Scenario, policy: C.Policy, executor: Optional[Executor] = None) -> Result:
    """Run one policy over the simulation year on the shared scenario."""
    nd, nc, nh, nt, ns = scn.demand.shape
    D = scn.demand
    price = scn.price * policy.price_scale
    P = prepare(scn, policy)
    k, cap_dc, cap_sw, fac = P["k"], P["cap_dc"], P["cap_sw"], P["fac"]
    re_q, alloc, lims = P["re_q"], P["alloc"], P["lims"]
    D_base, pool_hs, weights = P["D_base"], P["pool_hs"], P["weights"].copy()

    # 3. dispatch
    ch = np.zeros((nd, nc, nt))
    dis = np.zeros((nd, nc, nt))
    pd_ = np.zeros((nd, nc, nt))
    pc_plan = np.zeros((nd, nc, nt))
    soc = np.zeros((nd, nc, nt + 1))
    dam = np.zeros((nd, nc, nt))
    gdam = np.zeros((nd, nc, nt))
    r_dc = np.zeros((nd, nc, nt))
    r_sw = np.zeros((nd, nc, nt))
    prices = np.broadcast_to(TARIFF, (nd, nc, nt, ns)).copy()
    resp = np.ones((nd, nc, nt, ns))
    use_lp = np.zeros((nd, nc), dtype=bool)
    info: Dict[str, float] = {"lp_failures": 0}
    for d in range(nd):
        for c in range(nc):
            ch[d, c], dis[d, c], soc[d, c] = fixed_schedule(lims[d][c])

    if policy.dispatch == "stochastic":
        items = [cluster_day_item(P, policy, d, c) for d in range(nd) for c in range(nc)]
        chunks = [items[i:i + 40] for i in range(0, len(items), 40)]
        results = (list(executor.map(_solve_chunk, chunks)) if executor
                   else [_solve_chunk(ch_) for ch_ in chunks])
        flat = [r for chunk in results for r in chunk]
        for it, r in zip(items, flat):
            d, c = it["d"], it["c"]
            if not r["ok"]:
                info["lp_failures"] += 1
                continue
            pl = r["plan"]
            use_lp[d, c] = True
            ch[d, c], dis[d, c], pd_[d, c], soc[d, c] = pl.charge, pl.discharge, pl.pack_discharge, pl.soc
            pc_plan[d, c], dam[d, c], gdam[d, c] = pl.pack_charge, pl.dam, pl.gdam
            r_dc[d, c], r_sw[d, c] = pl.ready_dc, pl.ready_sw
            prices[d, c], resp[d, c] = pl.prices, pl.resp
            if pl.flex.sum() > 1e-9:
                weights[d, c] = pl.flex / pl.flex.sum()

    # 4. demand after shifting and price response; hub service
    D_post = D_base * resp[:, :, None] + pool_hs[:, :, :, None, :] * weights[:, :, None, :, None]
    fc_post = D_post * fac[:, :, None, :, None]
    fc_dc = (fc_post * (1 - SWAP_FRAC)).sum(axis=(2, 4))
    fc_sw = (fc_post * SWAP_FRAC).sum(axis=(2, 4))
    pool_post_fc = (pool_hs[:, :, :, None, :] * weights[:, :, None, :, None]
                    * fac[:, :, None, :, None])
    lpm = use_lp[..., None]
    buf_dc = 1 + C.READINESS_BUFFER
    buf_sw = 1 + C.PACK_BUFFER
    ready_dc = np.where(lpm, r_dc + (pool_post_fc * (1 - SWAP_FRAC)).sum(axis=(2, 4)) * buf_dc,
                        fc_dc * buf_dc)
    ready_sw = np.where(lpm, r_sw + (pool_post_fc * SWAP_FRAC).sum(axis=(2, 4)) * buf_sw,
                        fc_sw * buf_sw)
    act = hub_model(D_post, ready_dc, ready_sw, alloc, cap_dc, cap_sw, policy.reroute)

    # rule-based day-ahead purchase from the forecast service
    re = P["re_act"]
    grid_cap = (C.GRID_SANCTIONED_MW * SHARES)[None, :, None]
    fcs = hub_model(fc_post, fc_dc * buf_dc, fc_sw * buf_sw, alloc, cap_dc, cap_sw, policy.reroute)
    nl_fc = k * fcs.dc + k * fcs.swap + ch - dis - pd_
    dam = np.where(lpm, dam, np.minimum(np.maximum(0.0, nl_fc - re_q[1]), grid_cap))

    # 5. settlement: pack charging with real-time top-ups
    lim_q = np.array([[(l.q_floor, l.q_ceil, l.q_init, l.q_reserve) for l in row] for row in lims])
    target = np.where(lpm, pc_plan, act.swap)
    need = act.swap.sum(-1) + (pd_ / ETA).sum(-1)
    target = np.where(lpm, target * _safe_div(need, target.sum(-1))[..., None], target)
    pc = np.zeros_like(target)
    q = lim_q[..., 2].copy()
    rt_topups = 0
    q_min = np.full((nd, nc), np.inf)
    for t in range(nt):
        nxt = q + target[..., t] - act.swap[..., t] - pd_[..., t] / ETA
        add = np.maximum(0.0, lim_q[..., 0] - nxt)
        cut = np.maximum(0.0, nxt + add - lim_q[..., 1])
        rt_topups += int((add > 1e-6).sum())
        pc[..., t] = np.maximum(0.0, target[..., t] + add - cut)
        q = q + pc[..., t] - act.swap[..., t] - pd_[..., t] / ETA
        q_min = np.minimum(q_min, q)

    nl = np.maximum(0.0, k * act.dc + k * pc + ch - dis - pd_)
    re_used = np.minimum(re, nl)
    curtail = re - re_used
    need_g = nl - re_used
    shed_m = np.maximum(0.0, need_g - grid_cap)
    grid = need_g - shed_m
    shed = shed_m / k
    # day-ahead position = DAM + G-DAM + forward block; deviations settle in real time,
    # with DISCOM time-of-day supply used first when cheaper than RTM
    block = np.broadcast_to(P["block"][None], grid.shape)
    position = dam + gdam + block
    short = np.maximum(0.0, grid - position)
    long_ = np.maximum(0.0, position - grid)
    dcap = np.array([[l.discom_cap for l in row] for row in lims])[..., None]
    discom = np.where(TOD[None, None, :] < C.RT_MULTIPLIER * price, np.minimum(short, dcap), 0.0)
    rtm = short - discom

    rer_price = np.maximum(prices * (1 - C.REROUTE_DISCOUNT), (1 - C.TARIFF_BAND) * TARIFF)
    rev_seg = act.served_seg * prices + act.rer_seg * rer_price
    served_h = act.served_seg.sum(-1) + act.rer_seg.sum(-1)
    rev_h = rev_seg.sum(-1)
    avg_t = _safe_div(rev_h, served_h)
    rev_h = rev_h - shed * avg_t
    served_h = served_h - shed

    # monthly peak demand charge, spread over the days of each month
    month = MONTH_OF_DOY[scn.doys]
    mdays = np.bincount(MONTH_OF_DOY, minlength=12)
    dcharge = np.zeros((nd, nc))
    kva_rate_cr = C.DEMAND_CHARGE_KVA_MONTH * 1000.0 / C.POWER_FACTOR / C.CRORE   # per MW-month
    for m in range(12):
        sel = month == m
        if sel.any():
            dcharge[sel] = grid[sel].max(axis=(0, 2)) * kva_rate_cr / mdays[m]
    shift_incentive = C.SHIFT_INCENTIVE * (pool_hs.sum(2) * TARIFF).sum(-1) * TO_CR

    hw = np.array([w.name == "heatwave" for w in C.WEATHER])[scn.weather]
    var_rate = np.where(hw, C.VAR_OPEX_HEATWAVE, C.VAR_OPEX)
    meter = k * (act.dc + pc)
    daily = {
        "demand": D.sum(axis=(2, 3, 4)),
        "served": served_h.sum(-1),
        "revenue": rev_h.sum(-1) * TO_CR - shift_incentive,
        "shift_incentive": shift_incentive,
        "grid_cost": ((price * dam).sum(-1) + (price * GDAM_MULT * gdam).sum(-1)
                      + (P["fwd_price"][None, :, None] * block).sum(-1) + (TOD * discom).sum(-1)
                      + (C.RT_MULTIPLIER * price * rtm).sum(-1)
                      - (C.RT_SELLBACK * price * long_).sum(-1)) * TO_CR,
        "imbalance_cost": ((C.RT_MULTIPLIER - 1) * price * rtm
                           + (1 - C.RT_SELLBACK) * price * long_).sum(-1) * TO_CR,
        "gdam": gdam.sum(-1), "block": block.sum(-1), "discom": discom.sum(-1),
        "green": (re_used + np.minimum(gdam, grid)).sum(-1),
        "re_cost": C.RE_PRICE * re.sum(-1) * TO_CR,
        "deg_cost": (C.DEG_STATIONARY * dis + C.DEG_PACK * pd_).sum(-1) * TO_CR,
        "standby_cost": C.STANDBY_COST * (ready_dc + ready_sw).sum(-1) * TO_CR,
        "demand_charge": dcharge,
        "re_gen": re.sum(-1), "re_used": re_used.sum(-1), "curtailed": curtail.sum(-1),
        "grid": grid.sum(-1), "dam": dam.sum(-1), "rtm": rtm.sum(-1),
        "readiness_short": act.readiness_short.sum(-1),
        "overflow": act.overflow.sum(-1),
        "rerouted": act.rer_seg.sum(axis=(-1, -2)),
        "shed": shed.sum(-1),
        "demand_post": D_post.sum(axis=(2, 3, 4)),
        "loss_conversion": policy.losses[0] * meter.sum(-1),
        "loss_distribution": policy.losses[1] * meter.sum(-1),
        "loss_idle": policy.losses[2] * meter.sum(-1),
        "loss_storage": (ch * (1 - ETA) + dis * (1 / ETA - 1) + pd_ * (1 / ETA - 1)).sum(-1),
    }
    daily["var_opex"] = var_rate * daily["served"] * TO_CR
    daily["input"] = daily["re_used"] + daily["grid"]
    daily["energy_cost"] = daily["grid_cost"] + daily["re_cost"]

    cust_price = _safe_div(rev_seg.sum(-1), served_h + shed)
    hourly = {
        "demand": D.sum(axis=(2, 4)), "demand_post": D_post.sum(axis=(2, 4)),
        "served": served_h, "re_gen": re, "re_used": re_used, "grid": grid, "dam": dam,
        "soc": soc, "price": price, "charge": ch, "discharge": dis, "cust_price": cust_price,
        "seg_price": prices,
    }

    # tariff band: each segment's daily average tariff vs the previous day
    seg_avg = _safe_div(rev_seg.sum(2), (act.served_seg + act.rer_seg).sum(2))   # (d, c, s)
    band = np.abs(_safe_div(seg_avg[1:], seg_avg[:-1]) - 1.0)
    sel_b = band[seg_avg[:-1] > 0]
    info["tariff_band_max"] = float(sel_b.max()) if sel_b.size else 0.0
    info["reserve_compliance"] = float(np.mean(
        (soc[..., :-1] >= np.array([[l.s_reserve for l in row] for row in lims])[..., None] - 1e-6)
        & (q_min >= lim_q[..., 3])[..., None]
        & (grid <= grid_cap + 1e-6)))
    info["rt_pack_topup_hours_pct"] = rt_topups / (nd * nc * nt)
    info["peak_rate_inr_k_per_mw_day"] = PEAK_RATE
    return Result(policy.name, daily, hourly, info)


def kpis(res: Result, fixed_opex_cr: float, ai_cost: bool,
         mask: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Aggregate KPIs over all cluster-days, or over those selected by ``mask``.

    Fixed opex and the AI operating cost are allocated to cluster-days pro rata
    to cluster share, so cluster and weather margins carry their share.
    """
    d = res.daily
    if mask is None:
        mask = np.ones_like(d["served"], dtype=bool)
    alloc = (SHARES[None, :] / C.DAYS) * np.ones_like(d["served"])
    fixed = fixed_opex_cr * alloc[mask].sum()
    ai = ((C.AI_COST_CR_PER_DAY * C.DAYS + C.AI_OPS_FIXED_CR) * alloc[mask].sum()) if ai_cost else 0.0
    s = {key: float(v[mask].sum()) for key, v in d.items()}
    inp = s["input"]
    rec = C.REC_PRICE * max(0.0, C.RE_SHARE_TARGET * inp - s["green"]) * TO_CR
    opex_other = s["deg_cost"] + s["var_opex"] + s["standby_cost"] + s["demand_charge"] + rec
    ebitda = s["revenue"] - s["energy_cost"] - opex_other - fixed - ai
    return {
        "reliability": s["served"] / s["demand"],
        "losses": 1.0 - s["served"] / inp,
        "ebitda_margin": ebitda / s["revenue"],
        "ebitda_cr": ebitda,
        "revenue_cr": s["revenue"],
        "power_cost_per_kwh": s["energy_cost"] * C.CRORE / (s["served"] * 1e3),
        "re_wasted_pct": s["curtailed"] / s["re_gen"],
        "re_share_of_input": s["re_used"] / inp,
        "energy_cost_cr": s["energy_cost"],
        "imbalance_cr": s["imbalance_cost"],
        "demand_charge_cr": s["demand_charge"],
        "degradation_cr": s["deg_cost"],
        "standby_cr": s["standby_cost"],
        "var_opex_cr": s["var_opex"],
        "fixed_opex_cr": fixed,
        "ai_cost_cr": ai,
        "rec_cost_cr": rec,
        "shift_incentive_cr": s["shift_incentive"],
        "green_share_of_input": s["green"] / inp,
        "discom_share_of_input": s["discom"] / inp,
        "gdam_share_of_input": s["gdam"] / inp,
        "forward_share_of_input": s["block"] / inp,
        "served_gwh": s["served"] / 1e3,
        "demand_gwh": s["demand"] / 1e3,
        "rtm_share_of_grid": s["rtm"] / max(s["grid"], 1e-9),
        "readiness_short_pct": s["readiness_short"] / s["demand"],
        "overflow_pct": s["overflow"] / s["demand"],
        "rerouted_pct": s["rerouted"] / s["demand"],
        "shed_pct": s["shed"] / s["demand"],
        "price_response_demand_change_pct": s["demand_post"] / s["demand"] - 1.0,
        "loss_conversion_pct": s["loss_conversion"] / inp,
        "loss_distribution_pct": s["loss_distribution"] / inp,
        "loss_idle_pct": s["loss_idle"] / inp,
        "loss_storage_pct": s["loss_storage"] / inp,
        # energy left in pack inventory / battery SoC at day end and other residuals
        "loss_other_pct": (1.0 - s["served"] / inp) - (s["loss_conversion"] + s["loss_distribution"]
                                                       + s["loss_idle"] + s["loss_storage"]) / inp,
    }


def calibrate_fixed_opex(baseline: Result) -> float:
    """Fixed opex (INR crore / year) that sets the baseline EBITDA margin to 11%."""
    k0 = kpis(baseline, 0.0, ai_cost=False)
    days = baseline.daily["served"].shape[0]
    return (k0["ebitda_cr"] - C.TARGET_BASELINE_MARGIN * k0["revenue_cr"]) * C.DAYS / days


def example_bid_curve(scn: Scenario, policy: C.Policy, d: int, c: int) -> Dict[str, np.ndarray]:
    """Stepwise DAM bid curve for one cluster-day from P10/P50/P90 price solves."""
    P = prepare(scn, policy)
    it = cluster_day_item(P, policy, d, c)
    _, _, sig_dc, sig_sw = service_ratios(it, it["dfc_base"])
    return bid_curve(it["dfc_base"].sum(0), sig_dc, sig_sw, it["re_q"][1], it["price_q"], it["pool"],
                     it["flex_cap"], it["lim"], it["k"], block=it["block"], block_price=it["block_price"])
