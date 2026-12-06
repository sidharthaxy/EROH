"""Static assumptions and policy configurations for the EV energy framework.

Every number the model uses lives here so the assumptions table in the README
can be traced back to code. Units: power in MW, energy in MWh, prices in
INR/kWh (equivalently INR thousand per MWh), money reported in INR crore.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Dict, List, Tuple

SEED: int = 7
YEARS: int = 5                # synthetic history length
DAYS_PER_YEAR: int = 365
SIM_YEAR: int = 4             # 0-based: year 5 is the test / simulation year
TRAIN_YEARS: int = 4          # years 1-4 train the forecasters
DAYS: int = DAYS_PER_YEAR     # days simulated
HOURS: int = 24
HUBS_PER_CLUSTER: int = 24
N_WORKERS: int = 7            # processes for the per cluster-day optimiser

# --------------------------------------------------------------------------
# Network assets
# --------------------------------------------------------------------------
INSTALLED_MW: float = 1200.0
DC_MW: float = 720.0
SWAP_MW: float = 480.0
STATIONARY_MWH: float = 360.0
STATIONARY_C_RATE: float = 0.5          # 180 MW cap
SWAP_PACK_MWH: float = 240.0
GRID_SANCTIONED_MW: float = 900.0
RESERVE_SHARE: float = 0.05             # 5% of capacity + pack inventory uncommitted
RESERVE_MWH: float = 30.0               # 5% of 600 MWh storage
EFFECTIVE_HUB_CAPACITY: float = 0.40    # deliverable share of nameplate
PACK_CHARGER_SHARE: float = 0.50        # share of swap nameplate usable for rack charging
PACK_DISCHARGE_C: float = 0.25          # max pack-to-hub discharge, C-rate
PACK_OPERATING_FLOOR: float = 0.30      # packs kept >= 30% SoC for swap availability
SOC_MIN: float = 0.15                   # usable SoC window x SoH
SOC_MAX: float = 0.92
BATTERY_EFF: float = 0.95               # one-way, 90% round trip
KWH_PER_SWAP: float = 4.0               # average 2W/3W pack energy per swap


@dataclass(frozen=True)
class Cluster:
    """A metro cluster: share of capacity/demand, RE mix, heat sensitivity, climate."""

    name: str
    share: float
    solar_share: float
    heat_sensitivity: float
    latitude: float
    t_mean: float           # annual mean temperature, C
    t_amp: float            # seasonal amplitude, C
    t_peak_doy: int         # hottest day of year
    t_diurnal: float        # diurnal half-range, C
    wind_mean: float        # mean hub-height wind speed of the contracted farms, m/s


CLUSTERS: List[Cluster] = [
    Cluster("Delhi NCR", 0.26, 0.80, 1.25, 28.6, 25.0, 9.5, 150, 6.5, 6.6),
    Cluster("Mumbai MMR", 0.24, 0.75, 1.00, 19.1, 27.5, 2.5, 135, 3.5, 7.0),
    Cluster("Bengaluru", 0.22, 0.65, 0.80, 13.0, 24.0, 3.0, 105, 5.5, 7.4),
    Cluster("Hyderabad", 0.15, 0.80, 1.10, 17.4, 27.0, 5.0, 130, 6.5, 6.8),
    Cluster("Chennai", 0.13, 0.60, 1.00, 13.1, 29.0, 3.5, 150, 4.5, 7.6),
]

# --------------------------------------------------------------------------
# Weather day types and their seasonal probabilities (Jan..Dec, per cluster)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Weather:
    """A weather day type: physics offsets plus market/demand multipliers."""

    name: str
    temp_offset: float      # C added to daily mean
    diurnal_scale: float
    cloud: float            # mean cloud index (0 clear - 1 overcast)
    wind_speed: float       # multiplier on daily wind speed
    demand: float           # non-temperature demand multiplier (rain, etc.)
    evening_price: float    # multiplier on evening IEX MCP


WEATHER: List[Weather] = [
    Weather("normal", 0.0, 1.0, 0.15, 1.00, 1.00, 1.00),
    Weather("monsoon", -3.0, 0.5, 0.65, 1.12, 0.95, 0.95),
    Weather("heatwave", 4.5, 1.1, 0.25, 0.85, 1.00, 1.40),
    Weather("wind_lull_price_spike", 1.0, 1.0, 0.33, 0.62, 1.02, 1.60),
]
P_MONSOON: List[List[float]] = [
    [0, 0, 0, 0, 0, .15, .60, .60, .35, 0, 0, 0],
    [0, 0, 0, 0, 0, .45, .85, .80, .50, .10, 0, 0],
    [0, 0, 0, 0, .10, .40, .55, .55, .50, .40, .15, 0],
    [0, 0, 0, 0, 0, .35, .60, .60, .50, .25, 0, 0],
    [.05, 0, 0, 0, 0, .10, .20, .25, .25, .45, .65, .45],
]
P_HEATWAVE: List[List[float]] = [
    [0, 0, .10, .45, .70, .50, 0, 0, 0, 0, 0, 0],
    [0, 0, .20, .40, .45, .15, 0, 0, 0, 0, 0, 0],
    [0, 0, .25, .50, .35, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, .25, .55, .65, .25, 0, 0, 0, 0, 0, 0],
    [0, 0, .15, .40, .60, .50, .25, .10, 0, 0, 0, 0],
]
P_WIND_LULL: List[float] = [.15, .15, .14, .10, .10, .05, .04, .04, .05, .15, .16, .16]
WEATHER_PERSISTENCE: float = 0.55

# --------------------------------------------------------------------------
# Renewable physics
# --------------------------------------------------------------------------
PV_EFFICIENCY: float = 0.20
PV_TEMP_COEFF: float = 0.004            # per C above 25 C cell temperature
CLOUD_ATTENUATION: float = 0.80         # G = G_clear * (1 - 0.8 * cloud)
WIND_CUT_IN: float = 3.5
WIND_RATED: float = 12.0
WIND_CUT_OUT: float = 25.0
# RE contract size as a fraction of network forecast demand energy; chosen so
# RE is ~35-37% of baseline input energy (see README calibration note).
RE_CONTRACT_FRACTION: float = 0.34

# --------------------------------------------------------------------------
# Demand
# --------------------------------------------------------------------------
DAILY_DEMAND_MWH: float = 6000.0        # year-5 network average
DEMAND_GROWTH: float = 0.08             # per year over the 5-year history
DAILY_NOISE: float = 0.05               # AR(1) cluster-day noise
DAILY_NOISE_AR: float = 0.5
HOURLY_NOISE: float = 0.04              # cluster-hour noise
HUB_HOURLY_NOISE: float = 0.06          # hub-hour noise (not visible at cluster level)
HUB_SHARE_SIGMA: float = 0.70
HUB_SHARE_WINSOR_Z: float = 2.326       # cap raw lognormal hub draws at their P99
HEAT_THRESHOLD_C: float = 38.0
HEAT_UPLIFT: float = 0.145              # x heat sensitivity -> +12-18% above 38 C
SEASONAL_DEMAND_AMP: float = 0.04


@dataclass(frozen=True)
class Segment:
    """A customer segment with its tariff, daily shape, flexibility and price response."""

    name: str
    share: float
    tariff: float                         # reference INR/kWh
    peaks: Tuple[Tuple[float, float, float], ...]  # (hour, width_h, weight)
    base: float                           # flat share of the daily shape
    flexible: float                       # share of energy that can move in time
    swap_share: float                     # share served by battery swap
    weekend: float                        # weekend demand multiplier
    festival: float                       # festival-day multiplier
    elasticity: float                     # price elasticity of demand
    shift_share: float                    # share of the price response that shifts hours


SEGMENTS: List[Segment] = [
    Segment("retail", 0.35, 17.5, ((19.5, 2.2, 1.0),), 0.30, 0.10, 0.10,
            1.06, 1.10, -0.45, 0.30),
    Segment("ride_hailing", 0.40, 14.8, ((9.5, 1.8, 0.5), (18.5, 2.0, 0.5)), 0.30, 0.20, 0.50,
            0.93, 1.08, -0.75, 0.80),
    Segment("logistics", 0.25, 12.6, ((2.0, 2.0, 0.6), (13.0, 2.0, 0.4)), 0.25, 0.60, 0.55,
            0.85, 0.80, -0.35, 0.60),
]
# Festival days (day of year) and a pre-Diwali e-commerce logistics surge.
FESTIVAL_DOYS: Tuple[int, ...] = (0, 25, 70, 227, 245, 285, 304, 305, 358)
PRE_DIWALI_DAYS: Tuple[int, int] = (285, 303)
PRE_DIWALI_LOGISTICS: float = 1.15

# --------------------------------------------------------------------------
# Prices and costs
# --------------------------------------------------------------------------
# IEX day-ahead market clearing price (MCP) shape, INR/kWh, before landed charges.
IEX_MCP_SHAPE: List[float] = [
    4.9, 4.8, 4.7, 4.7, 4.8, 5.0,     # 00-05 night
    5.3, 5.5, 4.4, 3.4, 3.1, 3.0,     # 06-11 morning ramp, solar
    3.0, 3.0, 3.1, 3.4, 4.6, 6.6,     # 12-17 solar, evening ramp
    8.3, 8.8, 9.0, 8.6, 7.4, 5.8,     # 18-23 evening peak
]
IEX_MONTH_FACTOR: List[float] = [1.00, 0.98, 1.02, 1.07, 1.10, 1.04,
                                 0.90, 0.88, 0.95, 1.05, 1.00, 1.00]
IEX_HEAT_COUPLING: float = 0.03         # +3% MCP per C of daily max above 35 C
IEX_MCP_CAP: float = 10.0
LANDED_CHARGES: float = 1.2
PRICE_DAILY_NOISE: float = 0.05         # national
PRICE_HOURLY_NOISE: float = 0.03        # regional
EVENING_HOURS_FULL: Tuple[int, ...] = (18, 19, 20, 21, 22)
EVENING_HOURS_HALF: Tuple[int, ...] = (17, 23)
RT_MULTIPLIER: float = 1.35             # real-time / imbalance purchases
RT_SELLBACK: float = 0.80               # over-procured DA energy settles at 0.8x
RE_PRICE: float = 4.50                  # take-or-pay
DEG_STATIONARY: float = 2.20            # INR per kWh discharged
DEG_PACK: float = 3.10                  # INR per kWh discharged (pack-to-hub)
VAR_OPEX: float = 0.85                  # INR per kWh served
VAR_OPEX_HEATWAVE: float = 0.90
STANDBY_COST: float = 0.20              # INR per kWh of committed readiness (staff, standby)
DEMAND_CHARGE_KVA_MONTH: float = 250.0  # INR per kVA of monthly peak draw
POWER_FACTOR: float = 0.95
VOLL: float = 30.0                      # value of lost load, INR/kWh
TARGET_BASELINE_MARGIN: float = 0.11    # fixed opex calibrated to this
AI_COST_CR_PER_DAY: float = 0.05
TARIFF_BAND: float = 0.20               # +/-20% of previous day's average tariff
PRICE_RAMP: float = 1.50                # INR/kWh max change hour to hour
PRICING_MAX_ITER: int = 3
PRICING_TOL: float = 0.10               # INR/kWh convergence tolerance
REROUTE_DISCOUNT: float = 0.08

# Storage SoH (history)
SOH_STAT_FADE: float = 0.024            # per year at 25 C
SOH_TEMP_ACCEL: float = 0.03            # extra fade per C of daily mean above 25 C
SOH_PACK_HIGH: float = 0.93             # pack fleet sawtooth (annual refresh)
SOH_PACK_LOW: float = 0.89

# Targets
TARGET_RELIABILITY: float = 0.897
TARGET_LOSSES: float = 0.08
TARGET_MARGIN: float = 0.12

# Operational buffers (planning headroom over forecast) for rule-based policies
READINESS_BUFFER: float = 0.05          # DC readiness planned at forecast x 1.05
PACK_BUFFER: float = 0.05               # packs charged at forecast x 1.05
TOP_HOUR_FRACTION: float = 0.40         # flex energy leaves the top 40% hours
PLACEMENT_UTILISATION: float = 0.85     # placed flex energy keeps 15% headroom
FLEX_OVERFLOW_TOL: float = 0.10         # placed flex may overflow at most 10% at hubs

# Forecasting
QUANTILES: Tuple[float, float, float] = (0.10, 0.50, 0.90)
WX_TEMP_NOISE: float = 1.5              # day-ahead weather forecast error, C
WX_CLOUD_NOISE: float = 0.10
WX_WIND_NOISE: float = 0.15             # lognormal sigma on wind speed
HGB_PARAMS: Dict[str, float] = dict(max_iter=250, learning_rate=0.08, max_leaf_nodes=31,
                                    min_samples_leaf=40, random_state=SEED)
N_SCENARIOS: int = 10
CONSERVATIVE_ERROR_SCALE: float = 10.0 / 6.0   # conservative case inflates model errors

# Economics
AI_BUILD_CR: float = 40.0
DISCOUNT_RATE: float = 0.12
NPV_YEARS: int = 5

CRORE: float = 1e7                      # INR per crore

# --------------------------------------------------------------------------
# v3: procurement portfolio
# --------------------------------------------------------------------------
DISCOM_TOD_BASE: float = 7.0            # INR/kWh DISCOM energy charge (EV/HT category)
DISCOM_TOD_SOLAR: float = 0.80          # x base, 09:00-16:00
DISCOM_TOD_PEAK: float = 1.20           # x base, 18:00-22:00
DISCOM_CAP_SHARE: float = 0.20          # contracted DISCOM demand, share of grid connection
GDAM_PREMIUM_SOLAR: float = 0.05        # green DAM premium over DAM, 06:00-17:00
GDAM_PREMIUM_OTHER: float = 0.12
RE_SHARE_TARGET: float = 0.35           # RPO-style green share of input energy
REC_PRICE: float = 1.00                 # INR/kWh for any green-share shortfall
FORWARD_HOURS: Tuple[int, ...] = (17, 18, 19, 20, 21, 22)
FORWARD_PREMIUM: float = 0.03           # forward block price = 1.03 x last year's mean DAM price
# strategic sweep (RE size x wind share x evening forward block)
SWEEP_RE_MULT: Tuple[float, ...] = (0.85, 1.0, 1.2)
SWEEP_WIND_SHIFT: Tuple[float, ...] = (0.0, 0.15)
SWEEP_BLOCK_SHARE: Tuple[float, ...] = (0.0, 0.30)
SWEEP_DAY_STEP: int = 10                # sweep evaluates every 10th day
STRESS_WEIGHT: float = 0.25             # weight on the IEX +30% world in the sweep score
# Default only; run.py re-runs the procurement sweep and uses its choice.
PROCUREMENT_CHOICE: Dict[str, float] = dict(re_mult=1.0, wind_shift=0.15, block_share=0.30)

# v3: pricing inside the optimiser
PRICE_LADDER: Tuple[float, ...] = (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)
# Pass-through is cost-based: each cluster-day's tariff anchor moves by its own expected
# IEX-exposed cost change per delivered kWh (vs last year's same-hour price) / average tariff.
PASS_THROUGH_CAP: float = 0.10          # max +/-10% move of the daily tariff anchor
SHIFT_INCENTIVE: float = 0.05           # discount paid on time-shifted fleet energy

# v3: robustness and conservative economics
SEEDS: Tuple[int, ...] = (7, 11, 23, 42, 101)
SEED_DAY_STEP: int = 3                  # seed runs simulate every 3rd day of year 5
SENS_DAY_STEP: int = 2                  # sensitivities simulate every 2nd day
AI_OPS_FIXED_CR: float = 24.0           # pack-logistics vans (60 x INR 0.30 Cr) + data/staff (INR 6 Cr)
BUILD_CONTINGENCY: float = 0.25
BENEFIT_RAMP: Tuple[float, ...] = (0.40, 0.75, 1.0, 1.0, 1.0)
ATTRIBUTION_HAIRCUT: float = 0.20       # share of uplift that would happen without AI

BASE_LOSSES: Tuple[float, float, float] = (0.058, 0.024, 0.008)
AI_LOSSES: Tuple[float, float, float] = (0.046, 0.020, 0.004)
LOSS_NAMES: Tuple[str, str, str] = ("conversion", "distribution", "idle")


@dataclass(frozen=True)
class Policy:
    """Switches and parameters that define an operating policy.

    The baseline, every AI lever step and every sensitivity are expressed as a
    Policy so they all run through the same simulation on identical draws.
    """

    name: str
    forecast: str = "naive"             # naive (same hour last week) | model (P50)
    error_scale: float = 1.0            # inflate model forecast errors
    hub_swap_error: float = 0.48        # hub-level pack positioning MAPE
    time_shift: float = 0.0             # share of flexible energy moved
    reroute: float = 0.0                # share of hub overflow re-routed
    dispatch: str = "fixed"             # fixed | stochastic
    losses: Tuple[float, float, float] = BASE_LOSSES
    pricing: str = "static"             # static | optimised (price ladder inside the LP)
    pass_through: bool = True           # energy-cost pass-through of the tariff anchor
    ai_cost: bool = False
    n_scenarios: int = N_SCENARIOS
    voll: float = VOLL
    elasticity_scale: float = 1.0
    price_scale: float = 1.0            # IEX price sensitivity
    re_mult: float = 1.0                # RE contract size multiplier (procurement mix)
    wind_shift: float = 0.0             # added wind share of the RE contract
    block_share: float = 0.0            # evening forward block, share of avg cluster demand

    @property
    def loss_rate(self) -> float:
        """Total conversion + distribution + idle loss as a share of input."""
        return float(sum(self.losses))


BASELINE = Policy("baseline")


def lever_steps(proc: Dict[str, float] = None) -> List[Policy]:
    """Return the cumulative AI lever sequence, ending with the full AI policy.

    Args:
        proc: strategic procurement choice (re_mult, wind_shift, block_share);
            defaults to PROCUREMENT_CHOICE.
    """
    proc = PROCUREMENT_CHOICE if proc is None else proc
    steps: List[Policy] = [BASELINE]
    p = replace(BASELINE, name="+ forecasting", forecast="model", ai_cost=True)
    steps.append(p)
    p = replace(p, name="+ pack positioning", hub_swap_error=0.12)
    steps.append(p)
    p = replace(p, name="+ time shifting", time_shift=0.70)
    steps.append(p)
    p = replace(p, name="+ hub routing", reroute=0.35)
    steps.append(p)
    p = replace(p, name="+ stochastic dispatch", dispatch="stochastic")
    steps.append(p)
    p = replace(p, name="+ efficiency ops", losses=AI_LOSSES)
    steps.append(p)
    p = replace(p, name="+ price optimisation", pricing="optimised")
    steps.append(p)
    p = replace(p, name="+ procurement mix", **proc)
    steps.append(p)
    return steps


def build_policies(proc: Dict[str, float] = None) -> Tuple[List[Policy], Policy, Policy, Dict[str, Policy]]:
    """Lever steps, AI, conservative AI and sensitivity policies for a procurement choice."""
    steps = lever_steps(proc)
    ai = replace(steps[-1], name="ai")
    cons = replace(ai, name="ai_conservative", error_scale=CONSERVATIVE_ERROR_SCALE,
                   hub_swap_error=0.25, reroute=0.20)
    sens = {
        "VoLL INR 15/kWh": replace(ai, name="ai_voll15", voll=15.0),
        "VoLL INR 60/kWh": replace(ai, name="ai_voll60", voll=60.0),
        "Elasticity -50%": replace(ai, name="ai_elast_lo", elasticity_scale=0.5),
        "Elasticity +50%": replace(ai, name="ai_elast_hi", elasticity_scale=1.5),
        "IEX prices +30%": replace(ai, name="ai_iex30", price_scale=1.3),
        "IEX +30%, no procurement hedge": replace(ai, name="ai_iex30_nohedge", price_scale=1.3,
                                                  re_mult=1.0, wind_shift=0.0, block_share=0.0),
        "IEX prices +30% (baseline)": replace(BASELINE, name="baseline_iex30", price_scale=1.3),
        "No energy-cost pass-through": replace(ai, name="ai_no_passthrough", pass_through=False),
    }
    return steps, ai, cons, sens


_STEPS, AI, AI_CONSERVATIVE, SENSITIVITIES = build_policies()

# Headline results of v2 (trained forecasts, stochastic LP with an iterated
# duals -> prices loop, no procurement portfolio), kept for comparison.
V2_RESULTS: Dict[str, Dict[str, float]] = {
    "baseline": dict(reliability=0.793, losses=0.094, ebitda_margin=0.110, ebitda_cr=290),
    "ai": dict(reliability=0.919, losses=0.076, ebitda_margin=0.167, ebitda_cr=501),
    "ai_conservative": dict(reliability=0.888, losses=0.076, ebitda_margin=0.153, ebitda_cr=446),
}

# Headline results of the first version (assumed 15%/6% forecast errors,
# deterministic daily LP, +6% / -8% pricing rule), kept for comparison.
V1_RESULTS: Dict[str, Dict[str, float]] = {
    "baseline": dict(reliability=0.785, losses=0.096, ebitda_margin=0.110, ebitda_cr=292),
    "ai": dict(reliability=0.906, losses=0.076, ebitda_margin=0.206, ebitda_cr=639),
    "ai_conservative": dict(reliability=0.863, losses=0.077, ebitda_margin=0.194, ebitda_cr=574),
}
