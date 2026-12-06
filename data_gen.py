"""Synthetic 5-year hourly dataset per cluster.

Generates weather (temperature, irradiance, cloud index, wind speed), segment
demand, swap counts, IEX price, solar and wind output and battery SoH with
simple physics:

* PV:   P = eta * A * G * [1 - 0.004 (T_cell - 25)],  T_cell = T_amb + 25 G / 1000
* Wind: 0 below 3.5 m/s, (v^3 - vc^3)/(vr^3 - vc^3) up to rated 12 m/s, flat to
        25 m/s cut-out, 0 above.
* Demand: segment daily shapes x seasonality x weekends x festivals x heat
        (+12-18% above 38 C, scaled by cluster heat sensitivity) x AR noise,
        scaled so year-5 network demand averages ~6,000 MWh/day.
* IEX:  hourly MCP shape x month x heat coupling x evening spikes on heatwave
        and wind-lull days, capped at INR 10 + INR 1.2 landed charges.

Arrays use the axis order (day d over all years, cluster c, hour t[, segment s]).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

import config as C

MONTH_DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
MONTH_OF_DOY = np.repeat(np.arange(12), MONTH_DAYS)


def segment_profiles() -> np.ndarray:
    """Return normalised 24-hour shapes for each segment, shape (s, t)."""
    hours = np.arange(C.HOURS) + 0.5
    out = np.zeros((len(C.SEGMENTS), C.HOURS))
    for i, seg in enumerate(C.SEGMENTS):
        shape = np.full(C.HOURS, seg.base / C.HOURS)
        for centre, width, weight in seg.peaks:
            dist = np.abs(hours - centre)
            dist = np.minimum(dist, C.HOURS - dist)        # wrap around midnight
            g = np.exp(-0.5 * (dist / width) ** 2)
            shape += (1.0 - seg.base) * weight * g / g.sum()
        out[i] = shape / shape.sum()
    return out


def wind_power_curve(v: np.ndarray) -> np.ndarray:
    """Per-unit wind turbine output for hub-height speed ``v`` (m/s)."""
    vc, vr, vo = C.WIND_CUT_IN, C.WIND_RATED, C.WIND_CUT_OUT
    p = np.where(v < vc, 0.0, (v ** 3 - vc ** 3) / (vr ** 3 - vc ** 3))
    p = np.where(v >= vr, 1.0, p)
    return np.where(v > vo, 0.0, p)


def pv_power(g: np.ndarray, t_amb: np.ndarray) -> np.ndarray:
    """PV output per m2 (kW/m2): eta * G * [1 - 0.004 (T_cell - 25)]."""
    t_cell = t_amb + 25.0 * g / 1000.0
    return C.PV_EFFICIENCY * (g / 1000.0) * (1.0 - C.PV_TEMP_COEFF * (t_cell - 25.0))


def clear_sky_irradiance(lat: float, doy: np.ndarray) -> np.ndarray:
    """Clear-sky global horizontal irradiance (W/m2), shape (len(doy), 24)."""
    decl = np.radians(23.45) * np.sin(2 * np.pi * (284 + doy) / 365.0)
    omega = np.radians(15.0 * (np.arange(C.HOURS) + 0.5 - 12.5))
    phi = np.radians(lat)
    sin_el = (np.sin(phi) * np.sin(decl)[:, None]
              + np.cos(phi) * np.cos(decl)[:, None] * np.cos(omega)[None, :])
    return 1000.0 * np.clip(sin_el, 0.0, None) ** 1.15


@dataclass
class Dataset:
    """Five years of hourly data for all clusters."""

    weather: np.ndarray       # (d, c) day-type index
    temp: np.ndarray          # (d, c, t) C
    cloud: np.ndarray         # (d, c, t)
    irradiance: np.ndarray    # (d, c, t) W/m2
    wind_speed: np.ndarray    # (d, c, t) m/s
    demand: np.ndarray        # (d, c, t, s) MWh
    swaps: np.ndarray         # (d, c, t) count
    price: np.ndarray         # (d, c, t) INR/kWh landed
    solar: np.ndarray         # (d, c, t) MWh
    wind: np.ndarray          # (d, c, t) MWh
    soh_stat: np.ndarray      # (d, c)
    soh_pack: np.ndarray      # (d, c)
    festival: np.ndarray      # (d,) bool
    dow: np.ndarray           # (d,) 0 = Monday
    doy: np.ndarray           # (d,)
    year: np.ndarray          # (d,)

    @property
    def re(self) -> np.ndarray:
        """Total renewable output (d, c, t)."""
        return self.solar + self.wind


def _draw_weather(rng: np.random.Generator, nd: int, doy: np.ndarray) -> np.ndarray:
    """Seasonal Markov draw of day types per cluster."""
    nc = len(C.CLUSTERS)
    out = np.zeros((nd, nc), dtype=int)
    u_keep = rng.random((nd, nc))
    u_type = rng.random((nd, nc))
    month = MONTH_OF_DOY[doy]
    for c in range(nc):
        prev = 0
        for d in range(nd):
            m = month[d]
            p = np.array([0.0, C.P_MONSOON[c][m], C.P_HEATWAVE[c][m], C.P_WIND_LULL[m]])
            p[3] = min(p[3], max(0.0, 1.0 - p[1] - p[2]))
            p[0] = 1.0 - p[1:].sum()
            if u_keep[d, c] < C.WEATHER_PERSISTENCE and p[prev] > 0:
                out[d, c] = prev
            else:
                out[d, c] = int(np.searchsorted(np.cumsum(p), u_type[d, c] * 0.999999))
            prev = out[d, c]
    return out


def generate(seed: int = C.SEED) -> Dataset:
    """Generate the full synthetic history in a fixed draw order."""
    rng = np.random.default_rng(seed)
    nd = C.YEARS * C.DAYS_PER_YEAR
    nc, nt, ns = len(C.CLUSTERS), C.HOURS, len(C.SEGMENTS)
    d_idx = np.arange(nd)
    doy = d_idx % C.DAYS_PER_YEAR
    year = d_idx // C.DAYS_PER_YEAR
    dow = (d_idx + 2) % 7                     # history starts on a Wednesday
    month = MONTH_OF_DOY[doy]
    hours = np.arange(nt)

    weather = _draw_weather(rng, nd, doy)
    wx = C.WEATHER
    w_toff = np.array([w.temp_offset for w in wx])[weather]
    w_dscale = np.array([w.diurnal_scale for w in wx])[weather]
    w_cloud = np.array([w.cloud for w in wx])[weather]
    w_wind = np.array([w.wind_speed for w in wx])[weather]
    w_dem = np.array([w.demand for w in wx])[weather]
    w_evp = np.array([w.evening_price for w in wx])[weather]

    # ---- temperature ----
    anom = np.zeros((nd, nc))
    e = rng.standard_normal((nd, nc)) * 1.5
    for d in range(nd):
        anom[d] = (0.7 * anom[d - 1] if d else 0.0) + e[d]
    t_mean = np.array([cl.t_mean for cl in C.CLUSTERS])
    t_amp = np.array([cl.t_amp for cl in C.CLUSTERS])
    t_peak = np.array([cl.t_peak_doy for cl in C.CLUSTERS])
    t_diu = np.array([cl.t_diurnal for cl in C.CLUSTERS])
    daily_t = (t_mean[None] + t_amp[None] * np.cos(2 * np.pi * (doy[:, None] - t_peak[None]) / 365)
               + anom + w_toff)
    diurnal = np.cos(2 * np.pi * (hours - 15) / 24)
    temp = (daily_t[..., None] + (t_diu[None] * w_dscale)[..., None] * diurnal[None, None]
            + 0.6 * rng.standard_normal((nd, nc, nt)))

    # ---- cloud and irradiance ----
    cloud_day = np.clip(w_cloud + 0.08 * rng.standard_normal((nd, nc)), 0, 1)
    cloud = np.clip(cloud_day[..., None] + 0.08 * rng.standard_normal((nd, nc, nt)), 0, 1)
    g_cs = np.stack([clear_sky_irradiance(cl.latitude, doy) for cl in C.CLUSTERS], axis=1)
    irr = g_cs * (1.0 - C.CLOUD_ATTENUATION * cloud)
    pv_unit = pv_power(irr, temp)                                    # kW per m2

    # ---- wind ----
    v_mean = np.array([cl.wind_mean for cl in C.CLUSTERS])
    season_w = 1.0 + 0.25 * np.isin(month, [5, 6, 7]) - 0.12 * np.isin(month, [9, 10, 11, 0, 1])
    v_day = (v_mean[None] * season_w[:, None] * w_wind
             * np.exp(0.12 * rng.standard_normal((nd, nc))))
    diu_w = 1.0 + 0.15 * np.cos(2 * np.pi * (hours - 21) / 24)
    v = v_day[..., None] * diu_w[None, None] * np.exp(0.10 * rng.standard_normal((nd, nc, nt)))
    wind_unit = wind_power_curve(v)

    # ---- demand ----
    shares = np.array([cl.share for cl in C.CLUSTERS])
    heat = np.array([cl.heat_sensitivity for cl in C.CLUSTERS])
    prof = segment_profiles()
    seg_share = np.array([s.share for s in C.SEGMENTS])
    growth = (1.0 + C.DEMAND_GROWTH) ** (year - C.SIM_YEAR)
    season_d = 1.0 + C.SEASONAL_DEMAND_AMP * np.cos(2 * np.pi * (doy - 140) / 365)
    festival = np.isin(doy, C.FESTIVAL_DOYS)
    weekend = dow >= 5
    seg_day = np.ones((nd, ns))
    for i, s in enumerate(C.SEGMENTS):
        seg_day[:, i] *= np.where(weekend, s.weekend, 1.0) * np.where(festival, s.festival, 1.0)
    pre = (doy >= C.PRE_DIWALI_DAYS[0]) & (doy <= C.PRE_DIWALI_DAYS[1])
    seg_day[:, 2] *= np.where(pre, C.PRE_DIWALI_LOGISTICS, 1.0)
    noise_d = np.zeros((nd, nc))
    e = rng.standard_normal((nd, nc)) * C.DAILY_NOISE * np.sqrt(1 - C.DAILY_NOISE_AR ** 2)
    for d in range(nd):
        noise_d[d] = (C.DAILY_NOISE_AR * noise_d[d - 1] if d else 0.0) + e[d]
    heat_mult = 1.0 + (heat[None, :, None] * C.HEAT_UPLIFT
                       / (1.0 + np.exp(-(temp - C.HEAT_THRESHOLD_C) / 1.2)))
    rain_mult = 1.0 + (w_dem - 1.0) * heat[None]
    cl_day = (C.DAILY_DEMAND_MWH * shares[None] * growth[:, None] * season_d[:, None]
              * rain_mult * (1.0 + noise_d))                         # (d, c)
    hourly_noise = np.exp(C.HOURLY_NOISE * rng.standard_normal((nd, nc, nt))
                          - C.HOURLY_NOISE ** 2 / 2)
    demand = (cl_day[..., None, None] * (seg_share[:, None] * prof).T[None, None]
              * seg_day[:, None, None, :] * (heat_mult * hourly_noise)[..., None])
    y5 = year == C.SIM_YEAR
    demand *= C.DAILY_DEMAND_MWH / demand[y5].sum(axis=(1, 2, 3)).mean()
    swap_frac = np.array([s.swap_share for s in C.SEGMENTS])
    swaps = np.round((demand * swap_frac).sum(-1) * 1000.0 / C.KWH_PER_SWAP)

    # ---- renewable output, contract sized on year-5 demand ----
    re_daily = C.RE_CONTRACT_FRACTION * C.DAILY_DEMAND_MWH * shares
    solar_share = np.array([cl.solar_share for cl in C.CLUSTERS])
    pv_scale = re_daily * solar_share / pv_unit[y5].sum(-1).mean(0)
    wind_scale = re_daily * (1 - solar_share) / wind_unit[y5].sum(-1).mean(0)
    solar = pv_unit * pv_scale[None, :, None]
    wind = wind_unit * wind_scale[None, :, None]

    # ---- IEX price ----
    nat = 1.0 + C.PRICE_DAILY_NOISE * rng.standard_normal(nd)
    reg = 1.0 + C.PRICE_HOURLY_NOISE * rng.standard_normal((nd, nc, nt))
    tmax = temp.max(-1)
    heat_c = 1.0 + C.IEX_HEAT_COUPLING * np.clip(tmax - 35.0, 0, None)
    mcp = (np.array(C.IEX_MCP_SHAPE)[None, None] * np.array(C.IEX_MONTH_FACTOR)[month][:, None, None]
           * nat[:, None, None] * reg * heat_c[..., None])
    mult = np.ones((nd, nc, nt))
    for t in C.EVENING_HOURS_FULL:
        mult[:, :, t] = w_evp
    for t in C.EVENING_HOURS_HALF:
        mult[:, :, t] = 1.0 + 0.5 * (w_evp - 1.0)
    price = np.minimum(mcp * mult, C.IEX_MCP_CAP) + C.LANDED_CHARGES

    # ---- battery state of health ----
    tmean = temp.mean(-1)
    fade = C.SOH_STAT_FADE / 365 * (1 + C.SOH_TEMP_ACCEL * np.clip(tmean - 25, 0, None))
    soh_stat = 1.0 - np.cumsum(fade, axis=0)
    frac = (doy / 365.0)[:, None]
    soh_pack = (C.SOH_PACK_HIGH - (C.SOH_PACK_HIGH - C.SOH_PACK_LOW) * frac
                - 0.002 * np.clip(tmean - 30, 0, None))

    return Dataset(weather, temp, cloud, irr, v, demand, swaps, price, solar, wind,
                   soh_stat, soh_pack, festival, dow, doy, year)


def to_frame(ds: Dataset) -> pd.DataFrame:
    """Long-format hourly table (one row per cluster-hour)."""
    nd, nc, nt = ds.temp.shape
    d, c, t = np.meshgrid(np.arange(nd), np.arange(nc), np.arange(nt), indexing="ij")
    df = pd.DataFrame({
        "year": ds.year[d].ravel() + 1, "day_of_year": ds.doy[d].ravel(), "hour": t.ravel(),
        "cluster": np.array([cl.name for cl in C.CLUSTERS])[c].ravel(),
        "day_type": np.array([w.name for w in C.WEATHER])[ds.weather[d, c]].ravel(),
        "temperature_c": ds.temp.ravel().round(2), "irradiance_wm2": ds.irradiance.ravel().round(1),
        "cloud_index": ds.cloud.ravel().round(3), "wind_speed_ms": ds.wind_speed.ravel().round(2),
    })
    for i, s in enumerate(C.SEGMENTS):
        df[f"demand_{s.name}_mwh"] = ds.demand[..., i].ravel().round(3)
    df["swap_count"] = ds.swaps.ravel().astype(int)
    df["iex_price_inr_kwh"] = ds.price.ravel().round(3)
    df["solar_mwh"] = ds.solar.ravel().round(3)
    df["wind_mwh"] = ds.wind.ravel().round(3)
    df["soh_stationary"] = ds.soh_stat[d, c].ravel().round(4)
    df["soh_swap_packs"] = ds.soh_pack[d, c].ravel().round(4)
    return df


def save(ds: Dataset, path: str) -> int:
    """Write the dataset as gzipped CSV; return the file size in bytes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    to_frame(ds).to_csv(path, index=False, compression="gzip")
    return os.path.getsize(path)


def summary(ds: Dataset) -> Dict[str, float]:
    """A few calibration statistics of the generated history."""
    y5 = ds.year == C.SIM_YEAR
    freq = np.bincount(ds.weather.ravel(), minlength=len(C.WEATHER)) / ds.weather.size
    out = {f"freq_{w.name}": float(f) for w, f in zip(C.WEATHER, freq)}
    out["y5_demand_mwh_day"] = float(ds.demand[y5].sum(axis=(1, 2, 3)).mean())
    out["y1_demand_mwh_day"] = float(ds.demand[ds.year == 0].sum(axis=(1, 2, 3)).mean())
    out["y5_re_mwh_day"] = float(ds.re[y5].sum(axis=(1, 2)).mean())
    out["y5_mean_price"] = float(ds.price[y5].mean())
    out["y5_soh_stationary"] = float(ds.soh_stat[y5].mean())
    out["y5_soh_packs"] = float(ds.soh_pack[y5].mean())
    out["hours_above_38C_pct"] = float((ds.temp[y5] > 38).mean())
    return out


if __name__ == "__main__":
    data = generate()
    for k_, v_ in summary(data).items():
        print(f"{k_:24s} {v_:.3f}")
