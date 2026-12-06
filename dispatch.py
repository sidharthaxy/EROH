"""Battery, swap-pack, procurement and flexible-load dispatch.

* :func:`fixed_schedule` - baseline rule: charge the stationary battery
  00:00-05:00 to the top of its SoC window, discharge 18:00-22:00 back to the
  floor; packs recharge just in time; surplus RE is curtailed.
* :func:`solve_two_stage` - the AI optimiser: a two-stage stochastic LP per
  cluster-day (scipy ``linprog``, HiGHS) that maximises expected margin.
  First stage (shared by all scenarios): hourly DAM and green-DAM (G-DAM)
  purchases, customer prices (price-ladder weights per hour and segment),
  placement of flexible energy, DC and swap readiness, and the billed peak.
  Second stage (per scenario): RTM purchase at 1.35x, DISCOM time-of-day draw
  up to its contract demand, resale of surplus DAM / forward energy at 0.8x,
  stationary and pack dispatch, RE curtailment and unmet demand at VoLL.
  Constraints: hourly balance, SoC dynamics inside a 15-92% x SoH window plus
  the 5% reserve, 0.5C power cap, end-of-day SoC >= start, grid connection
  limit, a soft 35% green-energy share, and the pricing constraints in
  :mod:`pricing`. A strategic evening forward block enters as fixed supply.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

import config as C
import pricing as PR

T = C.HOURS
ETA = C.BATTERY_EFF
NSEG = len(C.SEGMENTS)
F_OFF = {"x": 0, "fm": T, "rdc": 2 * T, "rsw": 3 * T, "g": 4 * T, "peak": 5 * T, "sh": 5 * T + 1,
         "lam": 5 * T + 2}
S_NAMES = ("y", "z", "ch", "dis", "pc", "pd", "cur", "udc", "usw", "dsc")
S_OFF: Dict[str, int] = {n: i * T for i, n in enumerate(S_NAMES)}
S_OFF["s"] = len(S_NAMES) * T
S_OFF["q"] = S_OFF["s"] + T + 1
NS_BLOCK = S_OFF["q"] + T + 1
HOURS = np.arange(T)
TOD = C.DISCOM_TOD_BASE * np.where((HOURS >= 9) & (HOURS <= 16), C.DISCOM_TOD_SOLAR,
                                   np.where((HOURS >= 18) & (HOURS <= 22), C.DISCOM_TOD_PEAK, 1.0))
GDAM_MULT = 1.0 + np.where((HOURS >= 6) & (HOURS <= 17), C.GDAM_PREMIUM_SOLAR, C.GDAM_PREMIUM_OTHER)
PEAK_RATE = C.DEMAND_CHARGE_KVA_MONTH * 1000.0 / C.POWER_FACTOR / 30.0 / 1000.0  # INR k / MW-day


@dataclass(frozen=True)
class StorageLimits:
    """Per cluster-day storage and grid limits (MW / MWh)."""

    s_floor: float
    s_ceil: float
    p_stat: float
    q_floor: float
    q_ceil: float
    q_init: float
    q_reserve: float
    s_reserve: float
    pack_charge_max: float
    pack_discharge_max: float
    grid_cap: float
    discom_cap: float


def storage_limits(share: float, soh_stat: float, soh_pack: float) -> StorageLimits:
    """Scale storage, SoC window, reserve and grid limits to one cluster-day."""
    e_stat = C.STATIONARY_MWH * share
    e_pack = C.SWAP_PACK_MWH * share
    s_res = C.RESERVE_MWH * share * C.STATIONARY_MWH / (C.STATIONARY_MWH + C.SWAP_PACK_MWH)
    q_res = C.RESERVE_MWH * share - s_res
    q_floor = max(C.SOC_MIN, C.PACK_OPERATING_FLOOR) * e_pack * soh_pack + q_res
    q_ceil = C.SOC_MAX * e_pack * soh_pack
    return StorageLimits(
        s_floor=C.SOC_MIN * e_stat * soh_stat + s_res,
        s_ceil=C.SOC_MAX * e_stat * soh_stat,
        p_stat=C.STATIONARY_C_RATE * e_stat,
        q_floor=q_floor, q_ceil=q_ceil, q_init=0.5 * (q_floor + q_ceil),
        q_reserve=q_res, s_reserve=s_res,
        pack_charge_max=C.PACK_CHARGER_SHARE * C.SWAP_MW * share,
        pack_discharge_max=C.PACK_DISCHARGE_C * e_pack,
        grid_cap=C.GRID_SANCTIONED_MW * share,
        discom_cap=C.DISCOM_CAP_SHARE * C.GRID_SANCTIONED_MW * share,
    )


def fixed_schedule(lim: StorageLimits) -> tuple:
    """Baseline stationary battery rule: (charge, discharge, soc[25])."""
    usable = lim.s_ceil - lim.s_floor
    ch = np.zeros(T)
    dis = np.zeros(T)
    ch[0:5] = min(usable / ETA / 5.0, lim.p_stat)
    dis[18:22] = min(usable * ETA / 4.0, lim.p_stat)
    soc = lim.s_floor + np.concatenate([[0.0], np.cumsum(ETA * ch - dis / ETA)])
    return ch, dis, soc


@dataclass
class StochasticPlan:
    """Result of one two-stage solve (second-stage values are scenario means)."""

    dam: np.ndarray
    gdam: np.ndarray
    flex: np.ndarray
    ready_dc: np.ndarray
    ready_sw: np.ndarray
    peak: float
    charge: np.ndarray
    discharge: np.ndarray
    pack_charge: np.ndarray
    pack_discharge: np.ndarray
    soc: np.ndarray
    pack_soc: np.ndarray
    rtm: np.ndarray
    discom: np.ndarray
    unmet: np.ndarray
    prices: np.ndarray        # (24, s) customer price per hour and segment
    resp: np.ndarray          # (24, s) demand multiplier vs the reference tariff
    objective: float
    ok: bool


def _failed() -> StochasticPlan:
    z = np.zeros(T)
    o = np.ones((T, NSEG))
    return StochasticPlan(z, z, z, z, z, 0.0, z, z, z, z, np.zeros(T + 1), np.zeros(T + 1),
                          z, z, z, o * PR.TARIFF, o, np.nan, ok=False)


def solve_two_stage(seg_dem: np.ndarray, ratio: np.ndarray, sig_dc: np.ndarray,
                    sig_sw: np.ndarray, re: np.ndarray, price: np.ndarray,
                    flex_pool: float, flex_cap: np.ndarray, lim: StorageLimits, k: float,
                    voll: float = C.VOLL, pricing: bool = False, elasticity_scale: float = 1.0,
                    anchor: Optional[np.ndarray] = None, block: Optional[np.ndarray] = None,
                    block_price: float = 0.0) -> StochasticPlan:
    """Solve the two-stage stochastic dispatch + pricing LP for one cluster-day.

    Args:
        seg_dem: P50 forecast demand per hour and segment at reference tariffs (24, s).
        ratio: scenario demand multipliers (S, 24).
        sig_dc, sig_sw: share of DC / swap demand the hubs can serve (24,).
        re: scenario RE output (S, 24). price: scenario DAM price (S, 24).
        flex_pool: flexible energy to place (meter MWh); flex_cap: hourly cap (24,).
        lim: storage and grid limits. k: meter loss factor 1/(1-loss).
        voll: value of lost load (INR/kWh).
        pricing: if True the price ladder is free; otherwise prices stay at reference.
        elasticity_scale: multiplies segment elasticities.
        anchor: max demand-weighted average tariff per segment (s,).
        block: forward-contract energy per hour (24,), take-or-pay at ``block_price``.
    """
    S = ratio.shape[0]
    pi = 1.0 / S
    K = PR.K
    nlam = T * NSEG * K
    NF = F_OFF["lam"] + nlam
    nv = NF + S * NS_BLOCK
    block = np.zeros(T) if block is None else block
    anchor = PR.TARIFF if anchor is None else anchor
    sw = np.array([s.swap_share for s in C.SEGMENTS])
    mult = PR.ladder_demand_multipliers(elasticity_scale)                 # (s, K)
    plad = PR.ladder_prices()                                             # (s, K)
    base = seg_dem[:, :, None] * mult[None]                               # (t, s, K) demand per step
    a_dc = base * (1 - sw)[None, :, None]
    a_sw = base * sw[None, :, None]
    lam_idx = F_OFF["lam"] + np.arange(nlam).reshape(T, NSEG, K)
    lam_flat = lam_idx.reshape(T, -1)
    a_dc_f, a_sw_f = a_dc.reshape(T, -1), a_sw.reshape(T, -1)
    t = HOURS

    c = np.zeros(nv)
    lo = np.zeros(nv)
    hi = np.full(nv, np.inf)
    p_mean = price.mean(0)
    c[F_OFF["x"] + t] = p_mean
    c[F_OFF["g"] + t] = p_mean * GDAM_MULT
    c[F_OFF["rdc"] + t] = C.STANDBY_COST
    c[F_OFF["rsw"] + t] = C.STANDBY_COST
    c[F_OFF["peak"]] = PEAK_RATE
    c[F_OFF["sh"]] = C.REC_PRICE
    # revenue net of variable opex on the expected served energy
    serve = (1 - sw)[None, :] * sig_dc[:, None] + sw[None, :] * sig_sw[:, None]   # (t, s)
    c[lam_idx] = -(plad[None] - C.VAR_OPEX) * base * serve[:, :, None] * ratio.mean(0)[:, None, None]
    hi[F_OFF["x"] + t] = lim.grid_cap
    hi[F_OFF["g"] + t] = lim.grid_cap
    hi[F_OFF["fm"] + t] = flex_cap
    hi[F_OFF["peak"]] = lim.grid_cap
    hi[lam_idx] = 1.0
    if not pricing:                                   # fix prices at the reference step
        hi[lam_idx] = 0.0
        lo[lam_idx[:, :, PR.REF_STEP]] = hi[lam_idx[:, :, PR.REF_STEP]] = 1.0

    er, ec, ev, ur, uc, uv = [], [], [], [], [], []

    def add(rows, cols, vals, R, Cc, V):
        shape = np.broadcast(rows, cols, vals).shape
        R.append(np.broadcast_to(rows, shape).ravel())
        Cc.append(np.broadcast_to(cols, shape).ravel())
        V.append(np.broadcast_to(np.asarray(vals, float), shape).ravel())

    n_eq = 3 * T * S + 1 + T * NSEG
    n_ub = 4 * T * S + NSEG + 2 * (T - 1) * NSEG + 2 * NSEG + 1
    b_eq = np.zeros(n_eq)
    b_ub = np.zeros(n_ub)
    green_rhs = 0.0
    th = C.RE_SHARE_TARGET
    r_green = n_ub - 1
    for s in range(S):
        o = NF + s * NS_BLOCK
        v = {n: o + S_OFF[n] + t for n in S_NAMES}
        sv, qv = o + S_OFF["s"] + t, o + S_OFF["q"] + t
        c[v["y"]] = pi * C.RT_MULTIPLIER * price[s]
        c[v["z"]] = -pi * C.RT_SELLBACK * price[s]
        c[v["dsc"]] = pi * TOD
        c[v["dis"]] = pi * C.DEG_STATIONARY
        c[v["pd"]] = pi * C.DEG_PACK
        c[v["cur"]] = pi * 1e-4
        c[v["ch"]] = pi * 1e-5
        c[v["pc"]] = pi * 1e-5
        c[v["udc"]] = pi * voll * sig_dc
        c[v["usw"]] = pi * voll * sig_sw
        hi[v["y"]] = lim.grid_cap
        hi[v["dsc"]] = lim.discom_cap
        hi[v["ch"]] = lim.p_stat
        hi[v["dis"]] = lim.p_stat
        hi[v["pc"]] = lim.pack_charge_max
        hi[v["pd"]] = lim.pack_discharge_max
        hi[v["cur"]] = re[s]
        s_all = o + S_OFF["s"] + np.arange(T + 1)
        q_all = o + S_OFF["q"] + np.arange(T + 1)
        lo[s_all], hi[s_all] = lim.s_floor, lim.s_ceil
        lo[q_all], hi[q_all] = lim.q_floor, lim.q_ceil
        lo[s_all[0]] = hi[s_all[0]] = lim.s_floor
        lo[q_all[0]] = hi[q_all[0]] = lim.q_init
        lo[q_all[-1]] = lim.q_init
        rat = ratio[s][:, None]

        # balance: supply - load = 0, with load depending on the price ladder
        rb = 3 * T * s + t
        for col, val in ((F_OFF["x"] + t, 1.0), (F_OFF["g"] + t, 1.0), (v["y"], 1.0),
                         (v["dsc"], 1.0), (v["z"], -1.0), (v["cur"], -1.0), (v["dis"], 1.0),
                         (v["pd"], 1.0), (v["ch"], -1.0), (v["pc"], -k), (F_OFF["fm"] + t, -1.0),
                         (v["udc"], k * sig_dc)):
            add(rb, col, val, er, ec, ev)
        add(rb[:, None], lam_flat, -k * sig_dc[:, None] * rat * a_dc_f, er, ec, ev)
        b_eq[rb] = -re[s] - block
        rs = rb + T
        for col, val in ((sv + 1, 1.0), (sv, -1.0), (v["ch"], -ETA), (v["dis"], 1.0 / ETA)):
            add(rs, col, val, er, ec, ev)
        rq = rb + 2 * T
        for col, val in ((qv + 1, 1.0), (qv, -1.0), (v["pc"], -1.0), (v["pd"], 1.0 / ETA),
                         (v["usw"], -sig_sw)):
            add(rq, col, val, er, ec, ev)
        add(rq[:, None], lam_flat, sig_sw[:, None] * rat * a_sw_f, er, ec, ev)

        ru = 4 * T * s + t
        add(ru, v["udc"], -1.0, ur, uc, uv)
        add(ru, F_OFF["rdc"] + t, -1.0, ur, uc, uv)
        add(ru[:, None], lam_flat, rat * a_dc_f, ur, uc, uv)
        add(ru + T, v["usw"], -1.0, ur, uc, uv)
        add(ru + T, F_OFF["rsw"] + t, -1.0, ur, uc, uv)
        add((ru + T)[:, None], lam_flat, rat * a_sw_f, ur, uc, uv)
        for col, val in ((F_OFF["x"] + t, 1.0), (F_OFF["g"] + t, 1.0), (v["y"], 1.0),
                         (v["dsc"], 1.0), (v["z"], -1.0)):
            add(ru + 2 * T, col, val, ur, uc, uv)
        add(ru + 2 * T, F_OFF["peak"], -1.0, ur, uc, uv)
        b_ub[ru + 2 * T] = -block
        add(ru + 3 * T, v["z"], 1.0, ur, uc, uv)
        add(ru + 3 * T, F_OFF["x"] + t, -1.0, ur, uc, uv)
        b_ub[ru + 3 * T] = block
        # green share: th*total input - green <= shortfall
        for col, val in ((v["y"], th), (v["dsc"], th), (v["z"], -th), (v["cur"], 1 - th)):
            add(r_green, col, pi * val, ur, uc, uv)
        green_rhs += pi * (1 - th) * re[s].sum()
    add(r_green, F_OFF["x"] + t, th, ur, uc, uv)
    add(r_green, F_OFF["g"] + t, th - 1, ur, uc, uv)
    add(r_green, F_OFF["sh"], -1.0, ur, uc, uv)
    b_ub[r_green] = green_rhs - th * block.sum()

    r = 3 * T * S
    add(r, F_OFF["fm"] + t, 1.0, er, ec, ev)
    b_eq[r] = flex_pool
    rows = r + 1 + np.arange(T * NSEG).reshape(T, NSEG)
    add(rows[:, :, None], lam_idx, 1.0, er, ec, ev)                       # sum_k lambda = 1
    b_eq[rows] = 1.0

    r0 = 4 * T * S
    for j in range(NSEG):                                                  # competitive parity
        add(r0 + j, lam_idx[:, j, :], (plad[j][None] - anchor[j]) * base[:, j, :], ur, uc, uv)
    r1 = r0 + NSEG
    for j in range(NSEG):                                                  # ramp limit
        for tt in range(1, T):
            rr = r1 + 2 * ((tt - 1) * NSEG + j)
            add(rr, lam_idx[tt, j], plad[j], ur, uc, uv)
            add(rr, lam_idx[tt - 1, j], -plad[j], ur, uc, uv)
            add(rr + 1, lam_idx[tt, j], -plad[j], ur, uc, uv)
            add(rr + 1, lam_idx[tt - 1, j], plad[j], ur, uc, uv)
            b_ub[rr] = b_ub[rr + 1] = C.PRICE_RAMP
    r2 = r1 + 2 * (T - 1) * NSEG
    band = PR.energy_band(elasticity_scale)
    for j in range(NSEG):                                                  # own-hour energy band
        tot = seg_dem[:, j].sum()
        add(r2 + 2 * j, lam_idx[:, j, :], base[:, j, :], ur, uc, uv)
        b_ub[r2 + 2 * j] = (1 + band[j]) * tot
        add(r2 + 2 * j + 1, lam_idx[:, j, :], -base[:, j, :], ur, uc, uv)
        b_ub[r2 + 2 * j + 1] = -(1 - band[j]) * tot

    a_eq = coo_matrix((np.concatenate(ev), (np.concatenate(er), np.concatenate(ec))),
                      shape=(n_eq, nv)).tocsr()
    a_ub = coo_matrix((np.concatenate(uv), (np.concatenate(ur), np.concatenate(uc))),
                      shape=(n_ub, nv)).tocsr()
    res = linprog(c, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                  bounds=np.column_stack([lo, hi]), method="highs")
    if res.status != 0:
        return _failed()
    x = res.x
    blocks = x[NF:].reshape(S, NS_BLOCK)

    def sm(name: str, n: int = T) -> np.ndarray:
        return blocks[:, S_OFF[name]:S_OFF[name] + n].mean(0)

    lam = np.clip(x[lam_idx], 0, None)
    lam /= lam.sum(-1, keepdims=True)
    return StochasticPlan(
        dam=x[F_OFF["x"] + t], gdam=x[F_OFF["g"] + t], flex=x[F_OFF["fm"] + t],
        ready_dc=x[F_OFF["rdc"] + t], ready_sw=x[F_OFF["rsw"] + t], peak=float(x[F_OFF["peak"]]),
        charge=sm("ch"), discharge=sm("dis"), pack_charge=sm("pc"), pack_discharge=sm("pd"),
        soc=sm("s", T + 1), pack_soc=sm("q", T + 1), rtm=sm("y"), discom=sm("dsc"),
        unmet=sm("udc") * sig_dc + sm("usw") * sig_sw,
        prices=(lam * plad[None]).sum(-1), resp=(lam * mult[None]).sum(-1),
        objective=float(res.fun), ok=True,
    )


def sample_scenarios(q: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Sample ``n`` daily paths from hourly P10/P50/P90 quantiles ``q`` (3, 24).

    A day-level and an hour-level standard normal are mixed (0.8 / 0.6) and
    mapped through a piecewise-linear quantile function; n == 1 returns P50.
    """
    if n == 1:
        return q[1][None, :].copy()
    z = 0.8 * rng.standard_normal((n, 1)) + 0.6 * rng.standard_normal((n, T))
    up = (q[2] - q[1]) / 1.2816
    dn = (q[1] - q[0]) / 1.2816
    return np.clip(q[1] + np.where(z >= 0, z * up, z * dn), 0.0, None)


def bid_curve(seg_dem: np.ndarray, sig_dc: np.ndarray, sig_sw: np.ndarray, re: np.ndarray,
              price_q: np.ndarray, flex_pool: float, flex_cap: np.ndarray, lim: StorageLimits,
              k: float, block: Optional[np.ndarray] = None, block_price: float = 0.0) -> Dict[str, np.ndarray]:
    """Stepwise DAM bid curve from deterministic P10/P50/P90 price solves.

    Demand and RE are held at P50 and prices at reference; the DAM quantity
    bought when prices sit at each quantile gives one (price, quantity) step per
    hour. Quantities are made non-increasing in price, as buy bids require.
    """
    qty = []
    for i in range(3):
        plan = solve_two_stage(seg_dem, np.ones((1, T)), sig_dc, sig_sw, re[None], price_q[i][None],
                               flex_pool, flex_cap, lim, k, block=block, block_price=block_price)
        qty.append(plan.dam)
    qty = np.array(qty)
    order = np.argsort(price_q, axis=0)
    p_sorted = np.take_along_axis(price_q, order, 0)
    q_sorted = np.minimum.accumulate(np.take_along_axis(qty, order, 0), axis=0)
    return {"price": p_sorted, "quantity": q_sorted}
