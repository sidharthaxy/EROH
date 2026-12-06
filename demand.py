"""Simulation-year scenario: hub-level demand plus actuals and forecasts.

Takes year 5 (the forecasting test year) of the synthetic history and the
trained forecasts and builds the arrays every policy shares:

* hub demand = cluster segment demand x lognormal hub share (sigma 0.7) x
  6% hub-hour noise (renormalised so hubs add up to the cluster);
* hub capacity split evenly across the 24 hubs of a cluster, so the
  lognormal demand shares leave a few hubs congested;
* actual RE, IEX price, SoH, weather, plus P10/P50/P90 and naive forecasts.

All random draws are made here once from ``default_rng(SEED + 202)`` in a fixed
order; policies only scale them, so every policy sees identical draws.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np
from scipy.stats import norm

import config as C
from data_gen import Dataset
from forecasting import Forecasts


@dataclass
class Scenario:
    """Common inputs shared by every policy for the simulation year.

    Shapes use the axis order (day d, cluster c, hub h, hour t, segment s).
    """

    weather: np.ndarray          # (d, c) index into C.WEATHER
    temp: np.ndarray             # (d, c, t)
    demand: np.ndarray           # (d, c, h, t, s) MWh actual hub demand
    hub_share: np.ndarray        # (c, h) expected demand share of each hub
    cap_share: np.ndarray        # (c, h) share of cluster capacity at each hub
    alloc_z: np.ndarray          # (d, c, h) N(0,1) pack-positioning error driver
    price: np.ndarray            # (d, c, t) INR/kWh landed DAM price (actual)
    soh_stat: np.ndarray         # (d, c)
    soh_pack: np.ndarray         # (d, c)
    actual: Dict[str, np.ndarray]   # demand / re / price, (d, c, t)
    quant: Dict[str, np.ndarray]    # (3, d, c, t) P10/P50/P90
    naive: Dict[str, np.ndarray]    # (d, c, t)
    solar: np.ndarray            # (d, c, t) actual solar output of the current contract
    wind: np.ndarray             # (d, c, t) actual wind output of the current contract
    price_ref: np.ndarray        # (c, t) last year's mean landed DAM price by hour (pass-through reference)
    fwd_price: np.ndarray        # (c,) evening forward-block price, INR/kWh
    doys: np.ndarray             # (d,) day of year of each simulated day


def subset_scenario(scn: "Scenario", days: np.ndarray) -> "Scenario":
    """Scenario restricted to the given days (used by sweeps and seed runs)."""
    def cut(x: np.ndarray) -> np.ndarray:
        return x[days]
    return Scenario(
        weather=cut(scn.weather), temp=cut(scn.temp), demand=cut(scn.demand),
        hub_share=scn.hub_share, cap_share=scn.cap_share, alloc_z=cut(scn.alloc_z),
        price=cut(scn.price), soh_stat=cut(scn.soh_stat), soh_pack=cut(scn.soh_pack),
        actual={k: cut(v) for k, v in scn.actual.items()},
        quant={k: v[:, days] for k, v in scn.quant.items()},
        naive={k: cut(v) for k, v in scn.naive.items()},
        solar=cut(scn.solar), wind=cut(scn.wind), price_ref=scn.price_ref, fwd_price=scn.fwd_price,
        doys=cut(scn.doys))


def sigma_for_mape(mape: float) -> float:
    """Lognormal sigma whose mean-one multiplier has the given mean abs error.

    For X = exp(sigma Z - sigma^2/2), E|X - 1| = 2 (2 Phi(sigma/2) - 1).
    """
    if mape <= 0:
        return 0.0
    return float(2.0 * norm.ppf(0.5 + mape / 4.0))


def build_scenario(ds: Dataset, fc: Forecasts, seed: int = C.SEED, winsor: bool = True) -> Scenario:
    """Disaggregate year-5 cluster demand to hubs and bundle forecasts.

    With ``winsor`` the raw lognormal hub draws are capped at their 99th
    percentile, so a single tail draw cannot put a third of a cluster's demand
    on one hub sized at 1/24 of its capacity.
    """
    rng = np.random.default_rng(seed + 202)
    nc, nh, nt = len(C.CLUSTERS), C.HUBS_PER_CLUSTER, C.HOURS
    y = slice(C.SIM_YEAR * C.DAYS_PER_YEAR, (C.SIM_YEAR + 1) * C.DAYS_PER_YEAR)
    nd = C.DAYS_PER_YEAR
    prev = slice((C.SIM_YEAR - 1) * C.DAYS_PER_YEAR, C.SIM_YEAR * C.DAYS_PER_YEAR)

    raw = rng.lognormal(0.0, C.HUB_SHARE_SIGMA, size=(nc, nh))
    if winsor:
        raw = np.minimum(raw, np.exp(C.HUB_SHARE_SIGMA * C.HUB_SHARE_WINSOR_Z))
    hub_share = raw / raw.sum(1, keepdims=True)
    cap_share = np.full((nc, nh), 1.0 / nh)
    noise = np.exp(C.HUB_HOURLY_NOISE * rng.standard_normal((nd, nc, nh, nt)))
    w = hub_share[None, :, :, None] * noise
    w /= w.sum(2, keepdims=True)
    alloc_z = rng.standard_normal((nd, nc, nh))

    demand_cl = ds.demand[y]                                       # (d, c, t, s)
    demand = demand_cl[:, :, None, :, :] * w[..., None]
    return Scenario(
        weather=ds.weather[y], temp=ds.temp[y], demand=demand, hub_share=hub_share,
        cap_share=cap_share, alloc_z=alloc_z, price=ds.price[y], soh_stat=ds.soh_stat[y],
        soh_pack=ds.soh_pack[y], actual=fc.actual, quant=fc.quantiles, naive=fc.naive,
        solar=ds.solar[y], wind=ds.wind[y], price_ref=ds.price[prev].mean(axis=0),
        fwd_price=(1 + C.FORWARD_PREMIUM) * ds.price[prev][:, :, list(C.FORWARD_HOURS)].mean(axis=(0, 2)),
        doys=np.arange(nd),
    )
