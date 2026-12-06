"""Day-ahead quantile forecasts for cluster demand, RE output and IEX price.

One scikit-learn ``HistGradientBoostingRegressor(loss="quantile")`` per target
and quantile (P10/P50/P90), pooled across clusters with the cluster as a
categorical feature. Features: 24 h and 168 h lags, calendar, and a day-ahead
weather forecast (actual weather + noise). Demand is modelled as a ratio to its
trailing 7-day level so the trees can follow the 8%/yr growth. Train on years
1-4, test on year 5, compare with the naive "same hour last week" forecast.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

import config as C
from data_gen import Dataset

TARGETS: Tuple[str, ...] = ("demand", "re", "price")


@dataclass
class Forecasts:
    """Year-5 forecasts, each (365, c, t)."""

    quantiles: Dict[str, np.ndarray]    # target -> (3, d, c, t) P10/P50/P90
    naive: Dict[str, np.ndarray]        # target -> (d, c, t) same hour last week
    actual: Dict[str, np.ndarray]       # target -> (d, c, t)
    metrics: pd.DataFrame


def _series(ds: Dataset) -> Dict[str, np.ndarray]:
    """Hourly series per cluster, shape (c, n_hours)."""
    def flat(x: np.ndarray) -> np.ndarray:
        return np.moveaxis(x, 1, 0).reshape(x.shape[1], -1)
    return {"demand": flat(ds.demand.sum(-1)), "re": flat(ds.re), "price": flat(ds.price)}


def _lag(x: np.ndarray, k: int) -> np.ndarray:
    out = np.full_like(x, np.nan)
    out[:, k:] = x[:, :-k]
    return out


def _trailing_level(x: np.ndarray) -> np.ndarray:
    """Mean over hours [i-192, i-24): a 7-day level known a day ahead."""
    cs = np.concatenate([np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1)
    n = x.shape[1]
    out = np.full_like(x, np.nan)
    i = np.arange(192, n)
    out[:, i] = (cs[:, i - 24] - cs[:, i - 192]) / 168.0
    return out


def build_features(ds: Dataset, rng: np.random.Generator) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Feature table (one row per cluster-hour) and the target series."""
    nc = len(C.CLUSTERS)
    nd = ds.temp.shape[0]
    n = nd * C.HOURS
    ser = _series(ds)

    def flat(x: np.ndarray) -> np.ndarray:
        return np.moveaxis(x, 1, 0).reshape(nc, -1)

    # day-ahead weather forecast = actual + noise
    t_fc = flat(ds.temp) + C.WX_TEMP_NOISE * rng.standard_normal((nc, n))
    cloud_fc = np.clip(flat(ds.cloud) + C.WX_CLOUD_NOISE * rng.standard_normal((nc, n)), 0, 1)
    g_clear = flat(ds.irradiance) / np.maximum(1e-6, 1 - C.CLOUD_ATTENUATION * flat(ds.cloud))
    irr_fc = g_clear * (1 - C.CLOUD_ATTENUATION * cloud_fc)
    wind_fc = flat(ds.wind_speed) * np.exp(C.WX_WIND_NOISE * rng.standard_normal((nc, n)))
    tmax_fc = np.repeat(flat(ds.temp).reshape(nc, nd, C.HOURS).max(-1), C.HOURS, axis=1) \
        + C.WX_TEMP_NOISE * np.repeat(rng.standard_normal((nc, nd)), C.HOURS, axis=1)

    hour = np.tile(np.arange(C.HOURS), nd)
    day = np.repeat(np.arange(nd), C.HOURS)
    doy = ds.doy[day]
    cal = {
        "hour": hour, "dow": ds.dow[day], "month": np.minimum(doy // 31, 11),
        "doy_sin": np.sin(2 * np.pi * doy / 365), "doy_cos": np.cos(2 * np.pi * doy / 365),
        "festival": ds.festival[day].astype(int),
    }
    level = _trailing_level(ser["demand"])
    re_scale = ser["re"].mean(axis=1, keepdims=True)
    rows: List[pd.DataFrame] = []
    for c in range(nc):
        f = pd.DataFrame({"cluster": c, **cal})
        f["day"] = day
        f["t_fc"], f["tmax_fc"] = t_fc[c], tmax_fc[c]
        f["cloud_fc"], f["irr_fc"], f["wind_fc"] = cloud_fc[c], irr_fc[c], wind_fc[c]
        f["t_fc_nat"] = t_fc.mean(0)
        f["dem_lag24"] = _lag(ser["demand"], 24)[c] / level[c]
        f["dem_lag168"] = _lag(ser["demand"], 168)[c] / level[c]
        f["re_lag24"] = _lag(ser["re"], 24)[c] / re_scale[c]
        f["re_lag168"] = _lag(ser["re"], 168)[c] / re_scale[c]
        f["px_lag24"] = _lag(ser["price"], 24)[c]
        f["px_lag168"] = _lag(ser["price"], 168)[c]
        f["level"] = level[c]
        f["re_scale"] = re_scale[c, 0]
        f["y_demand"] = ser["demand"][c] / level[c]
        f["y_re"] = ser["re"][c] / re_scale[c]
        f["y_price"] = ser["price"][c]
        f["naive_demand"] = _lag(ser["demand"], 168)[c]
        f["naive_re"] = _lag(ser["re"], 168)[c]
        f["naive_price"] = _lag(ser["price"], 168)[c]
        f["act_demand"], f["act_re"], f["act_price"] = ser["demand"][c], ser["re"][c], ser["price"][c]
        rows.append(f)
    return pd.concat(rows, ignore_index=True), ser


FEATURES: Dict[str, List[str]] = {
    "demand": ["cluster", "hour", "dow", "month", "doy_sin", "doy_cos", "festival", "t_fc",
               "tmax_fc", "cloud_fc", "dem_lag24", "dem_lag168"],
    "re": ["cluster", "hour", "doy_sin", "doy_cos", "t_fc", "cloud_fc", "irr_fc", "wind_fc",
           "re_lag24", "re_lag168"],
    "price": ["cluster", "hour", "dow", "month", "doy_sin", "doy_cos", "t_fc", "tmax_fc",
              "t_fc_nat", "wind_fc", "px_lag24", "px_lag168"],
}


def _scale_back(target: str, pred: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    if target == "demand":
        return pred * df["level"].to_numpy()
    if target == "re":
        return np.clip(pred, 0, None) * df["re_scale"].to_numpy()
    return pred


def _mape(a: np.ndarray, f: np.ndarray) -> float:
    m = a > 1e-6
    return float(np.mean(np.abs(f[m] - a[m]) / a[m]))


def _wape(a: np.ndarray, f: np.ndarray) -> float:
    return float(np.abs(f - a).sum() / a.sum())


def train_and_forecast(ds: Dataset, seed: int = C.SEED, fast: bool = False) -> Forecasts:
    """Fit P10/P50/P90 models on years 1-4 and forecast year 5.

    ``fast`` (used for the extra seeds) trains on every 3rd row with 100 trees.
    """
    rng = np.random.default_rng(seed + 101)
    df, _ = build_features(ds, rng)
    train_days = C.TRAIN_YEARS * C.DAYS_PER_YEAR
    test0 = C.SIM_YEAR * C.DAYS_PER_YEAR
    tr = df[(df["day"] >= 9) & (df["day"] < train_days)].dropna()
    params = dict(C.HGB_PARAMS)
    if fast:
        tr = tr.iloc[::3]
        params["max_iter"] = 100
    te = df[df["day"] >= test0].copy()
    nc = len(C.CLUSTERS)

    def to_cube(v: np.ndarray) -> np.ndarray:
        # te rows are ordered cluster-major, then day, then hour
        return np.moveaxis(v.reshape(nc, C.DAYS_PER_YEAR, C.HOURS), 0, 1)

    quant: Dict[str, np.ndarray] = {}
    naive: Dict[str, np.ndarray] = {}
    actual: Dict[str, np.ndarray] = {}
    records = []
    for target in TARGETS:
        cols = FEATURES[target]
        preds = []
        for q in C.QUANTILES:
            model = HistGradientBoostingRegressor(loss="quantile", quantile=q,
                                                  categorical_features=[0], **params)
            model.fit(tr[cols].to_numpy(), tr[f"y_{target}"].to_numpy())
            preds.append(_scale_back(target, model.predict(te[cols].to_numpy()), te))
        p = np.sort(np.stack(preds), axis=0)                       # no quantile crossing
        a = te[f"act_{target}"].to_numpy()
        nv = te[f"naive_{target}"].to_numpy()
        quant[target] = np.stack([to_cube(x) for x in p])
        naive[target] = to_cube(nv)
        actual[target] = to_cube(a)
        cover = float(np.mean((a >= p[0]) & (a <= p[2])))
        if target == "re":      # MAPE is undefined at night; use daylight / non-zero hours
            m = a > 0.05 * a.max()
            mape_m, mape_n = _mape(a[m], p[1][m]), _mape(a[m], nv[m])
        else:
            mape_m, mape_n = _mape(a, p[1]), _mape(a, nv)
        records.append({
            "target": target, "model_mape_p50": mape_m, "naive_mape_same_hour_last_week": mape_n,
            "mape_improvement_pct": 1 - mape_m / mape_n,
            "model_wape_p50": _wape(a, p[1]), "naive_wape": _wape(a, nv),
            "p10_p90_coverage": cover, "train_rows": len(tr), "test_rows": len(te),
        })
    return Forecasts(quant, naive, actual, pd.DataFrame(records))
