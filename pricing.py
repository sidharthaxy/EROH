"""Customer pricing solved inside the dispatch LP (v3).

scipy's HiGHS interface offers LP/MILP but no QP, so price is modelled as a
*price ladder*: for every hour and segment the LP chooses weights lambda_k over
nine published price steps p_k = p_ref x (1 + {-20%..+20%}). Demand at step k
is D0 x (p_k / p_ref)^eps, so demand, revenue and every energy constraint stay
linear in lambda and the LP finds the joint price + dispatch optimum in one
solve (no duals -> prices iteration). A tariff menu of discrete steps is also
how dynamic EV tariffs are published.

Constraints added to the LP (see dispatch.solve_two_stage):
* sum_k lambda = 1 per hour and segment;
* competitive parity: the day's demand-weighted average tariff <= anchor,
  where anchor = p_ref x (1 + energy-cost pass-through);
* ramp: |p(t) - p(t-1)| <= INR 1.50/kWh;
* own-hour vs shifting: each segment's daily energy may change by at most its
  own-hour share of the response, (1 - shift_share) x |eps| x 20%, so the rest
  of the response must be re-timing rather than lost or induced sessions.
"""
from __future__ import annotations

import numpy as np

import config as C

TARIFF = np.array([s.tariff for s in C.SEGMENTS])
ELAST = np.array([s.elasticity for s in C.SEGMENTS])
SHIFT = np.array([s.shift_share for s in C.SEGMENTS])
STEPS = np.array(C.PRICE_LADDER)
K = len(STEPS)
REF_STEP = int(np.argmin(np.abs(STEPS)))


def ladder_prices(p_ref: np.ndarray = TARIFF) -> np.ndarray:
    """Price at each ladder step, shape (s, K)."""
    return p_ref[:, None] * (1.0 + STEPS[None, :])


def ladder_demand_multipliers(elasticity_scale: float = 1.0) -> np.ndarray:
    """Demand multiplier (p_k / p_ref)^eps at each step, shape (s, K)."""
    return (1.0 + STEPS[None, :]) ** (ELAST * elasticity_scale)[:, None]


def energy_band(elasticity_scale: float = 1.0) -> np.ndarray:
    """Max relative change of each segment's daily energy (own-hour response only)."""
    return (1.0 - SHIFT) * np.abs(ELAST * elasticity_scale) * max(abs(STEPS.min()), STEPS.max())


def pass_through(load: np.ndarray, re: np.ndarray, block: np.ndarray, discom_cap: float,
                 tod: np.ndarray, price_fc: np.ndarray, price_ref: np.ndarray, delivered: float,
                 enabled: bool = True) -> float:
    """Cost-based daily tariff-anchor adjustment (fuel and power purchase cost adjustment).

    Only the operator's own IEX exposure is passed through: forecast meter load
    less RE, forward-block energy and the DISCOM time-of-day supply it would use,
    times the forecast change in IEX price versus last year's same-hour price,
    per delivered kWh, relative to the average tariff. Capped at +/-10%.

    Args:
        load, re, block, tod, price_fc, price_ref: hourly arrays (24,).
        discom_cap: DISCOM contract demand (MW). delivered: forecast delivered MWh.
    """
    if not enabled or delivered <= 0:
        return 0.0
    resid = np.maximum(0.0, load - re - block)
    discom = np.where(tod < C.RT_MULTIPLIER * price_fc, np.minimum(discom_cap, resid), 0.0)
    exposed = resid - discom
    dcost = float((exposed * (price_fc - price_ref)).sum()) / delivered
    avg_tariff = float((TARIFF * np.array([s.share for s in C.SEGMENTS])).sum())
    return float(np.clip(dcost / avg_tariff, -C.PASS_THROUGH_CAP, C.PASS_THROUGH_CAP))
