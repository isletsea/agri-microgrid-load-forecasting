"""
physics_model.py
================
Physics-driven baseline for agricultural irrigation pump load.

Implements the water-balance chain used in the project:

    weather  ->  ET0 (Hargreaves)  ->  ETc = Kc(t) * ET0
             ->  two-layer soil water balance  ->  irrigation demand W(t)
             ->  hydraulic pump power P = rho * g * H * W * A / (3.6e6 * eta)

Optionally, a pump-efficiency health index (PEHI) is estimated from measured
electrical power and used to recalibrate the rated efficiency online.

All units are SI-consistent except rainfall / irrigation, which are in mm/day,
and power, which is in kW. The 3.6e6 divisor converts mm*m^2/day of hydraulic
energy into kWh.

Author: Yihan Yu (https://github.com/isletsea)
License: MIT (see LICENSE)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Physical constants
# ----------------------------------------------------------------------------
RHO_W = 1000.0        # water density, kg/m3
G = 9.81              # gravity, m/s2
MM_M2_TO_M3 = 1e-3    # mm over m2 -> m3
J_TO_KWH = 1.0 / 3.6e6


@dataclass
class SiteConfig:
    """Agronomic and hydraulic parameters of one irrigated plot."""

    latitude_deg: float = 38.5      # Ningxia Hedong irrigation district
    pump_head_m: float = 18.0       # static + friction head
    eta_rated: float = 0.78         # rated pump unit efficiency
    area_ha: float = 1.5            # irrigated area
    root_depth_mm: float = 300.0    # effective root zone
    fc_surface: float = 0.32        # field capacity, surface layer
    lambda_perc: float = 0.4        # percolation coefficient to deep layer
    theta_surface_opt: float = 0.30
    theta_deep_opt: float = 0.33
    mu_deep: float = 0.35           # weight of the deep-layer term

    @property
    def area_m2(self) -> float:
        return self.area_ha * 10_000.0


# ----------------------------------------------------------------------------
# 1. Reference evapotranspiration (Hargreaves, radiation-based)
# ----------------------------------------------------------------------------
def extraterrestrial_radiation(doy: np.ndarray, latitude_deg: float) -> np.ndarray:
    """Ra in MJ/m2/day (FAO-56, eq. 21-25)."""
    lat = np.radians(latitude_deg)
    dr = 1.0 + 0.033 * np.cos(2.0 * np.pi * doy / 365.0)
    decl = 0.409 * np.sin(2.0 * np.pi * doy / 365.0 - 1.39)
    ws = np.arccos(np.clip(-np.tan(lat) * np.tan(decl), -1.0, 1.0))
    ra = (24.0 * 60.0 / math.pi) * 0.0820 * dr * (
        ws * np.sin(lat) * np.sin(decl) + np.cos(lat) * np.cos(decl) * np.sin(ws)
    )
    return ra


def et0_hargreaves(t_mean, t_max, t_min, doy, latitude_deg: float) -> np.ndarray:
    """Reference evapotranspiration ET0 in mm/day."""
    ra = extraterrestrial_radiation(np.asarray(doy, dtype=float), latitude_deg)
    t_range = np.maximum(np.asarray(t_max) - np.asarray(t_min), 0.1)
    return 0.0023 * (np.asarray(t_mean) + 17.8) * np.sqrt(t_range) * ra


# ----------------------------------------------------------------------------
# 2. Dynamic crop coefficient
# ----------------------------------------------------------------------------
def kc_dynamic(t: np.ndarray, gdd: np.ndarray, kc_base: float = 0.75,
               beta: float = 0.12, gamma: float = 1.5e-3,
               t_plant: int = 0, t_growth: int = 150) -> np.ndarray:
    """Kc(t) = kc_base + beta*sin(2*pi*(t-t_plant)/T_growth) + gamma*GDD(t)."""
    t = np.asarray(t, dtype=float)
    return (kc_base
            + beta * np.sin(2.0 * np.pi * (t - t_plant) / t_growth)
            + gamma * np.asarray(gdd, dtype=float))


def growing_degree_days(t_mean: np.ndarray, base_temp: float = 10.0) -> np.ndarray:
    """Cumulative GDD."""
    daily = np.maximum(np.asarray(t_mean, dtype=float) - base_temp, 0.0)
    return np.cumsum(daily)


# ----------------------------------------------------------------------------
# 3. Two-layer soil water balance
# ----------------------------------------------------------------------------
def soil_water_balance(et0: np.ndarray, rainfall: np.ndarray, cfg: SiteConfig,
                       theta_s0: float = 0.28, theta_d0: float = 0.30):
    """Simulate surface/deep volumetric water content and the storage change.

    Returns (theta_surface, theta_deep, delta_swc_mm) where delta_swc_mm is the
    storage change expressed in mm over the root zone.
    """
    n = len(et0)
    theta_s = np.zeros(n)
    theta_d = np.zeros(n)
    delta_mm = np.zeros(n)

    theta_s[0], theta_d[0] = theta_s0, theta_d0
    for t in range(n):
        if t == 0:
            continue
        # surface layer: evaporation + rainfall (volumetric, 1 m equivalent)
        d_theta = -0.7 * et0[t] / 1000.0 + rainfall[t] / 1000.0
        theta_s[t] = np.clip(theta_s[t - 1] + d_theta, 0.15, 0.40)

        # deep layer fed by percolation from the surface layer
        inflow = cfg.lambda_perc * max(0.0, theta_s[t - 1] - cfg.fc_surface)
        theta_d[t] = np.clip(theta_d[t - 1] + inflow - 0.002, 0.18, 0.42)

        delta_mm[t] = ((theta_s[t] - theta_s[t - 1])
                       + (theta_d[t] - theta_d[t - 1])) * 1000.0 * (cfg.root_depth_mm / 1000.0)
    return theta_s, theta_d, delta_mm


def theoretical_irrigation(etc: np.ndarray, rainfall: np.ndarray,
                           delta_swc_mm: np.ndarray) -> np.ndarray:
    """W_irr(t) = ETc(t) - R(t) + dSWC(t), clipped at zero."""
    return np.maximum(0.0, etc - rainfall + delta_swc_mm)


# ----------------------------------------------------------------------------
# 4. Optimal irrigation depth (two-layer objective)
# ----------------------------------------------------------------------------
def optimal_irrigation_depth(w_ref: float, et0_t: float, rain_t: float,
                             theta_s_prev: float, theta_d_prev: float,
                             cfg: SiteConfig, n_candidates: int = 60) -> float:
    """Pick the irrigation depth W that drives both soil layers to their optimum.

    minimises (theta_s_opt - theta_s_pred)^2 + mu*(theta_d_opt - theta_d_pred)^2
    plus a small regularisation towards the water-balance estimate w_ref.
    """
    candidates = np.clip(w_ref + np.linspace(-15.0, 15.0, n_candidates), 0.0, 60.0)
    losses = np.empty_like(candidates)
    ref = max(w_ref, 1.0)

    for i, w in enumerate(candidates):
        balance = (w - et0_t - rain_t) / cfg.root_depth_mm
        theta_s_next = np.clip(theta_s_prev + balance, 0.15, 0.42)
        theta_d_next = np.clip(theta_d_prev + cfg.lambda_perc
                               * max(0.0, theta_s_next - cfg.fc_surface), 0.18, 0.42)
        reg = 0.1 * ((w - ref) / ref) ** 2
        losses[i] = ((cfg.theta_surface_opt - theta_s_next) ** 2
                     + cfg.mu_deep * (cfg.theta_deep_opt - theta_d_next) ** 2
                     + reg)
    return float(candidates[int(np.argmin(losses))])


# ----------------------------------------------------------------------------
# 5. Hydraulic power conversion
# ----------------------------------------------------------------------------
def pump_power_kw(w_mm: float, eta: float, cfg: SiteConfig) -> float:
    """P[kW] = rho * g * H * (W/1000) * A / (3.6e6 * eta)."""
    hydraulic_energy_j = RHO_W * G * cfg.pump_head_m * (w_mm * MM_M2_TO_M3) * cfg.area_m2
    return hydraulic_energy_j * J_TO_KWH / eta


def pehi(p_measured_kw: float, w_actual_mm: float, cfg: SiteConfig) -> float:
    """Pump efficiency health index: eta_actual / eta_rated."""
    flow_m3 = w_actual_mm * MM_M2_TO_M3 * cfg.area_m2
    eta_actual = (RHO_W * G * cfg.pump_head_m * flow_m3) / (p_measured_kw / J_TO_KWH)
    return eta_actual / cfg.eta_rated


def calibrate_efficiency(pehi_value: float, cfg: SiteConfig,
                         floor: float = 0.5) -> float:
    """Degrade the rated efficiency when the health index drops."""
    if pehi_value > 0.9:
        return cfg.eta_rated
    return max(floor * cfg.eta_rated, pehi_value * cfg.eta_rated)


# ----------------------------------------------------------------------------
# 6. End-to-end physics baseline over a dataframe of daily weather
# ----------------------------------------------------------------------------
def run_physics_baseline(df: pd.DataFrame, cfg: SiteConfig | None = None) -> pd.DataFrame:
    """Add physics-derived columns to a weather/soil dataframe.

    Expected input columns: et0, rainfall, theta_surface, theta_deep, gdd,
    t_mean (optional), p_actual (optional, for PEHI calibration).
    """
    cfg = cfg or SiteConfig()
    out = df.copy().reset_index(drop=True)

    etc = kc_dynamic(np.arange(len(out)), out["gdd"].to_numpy()) * out["et0"].to_numpy()
    w_ref = theoretical_irrigation(etc, out["rainfall"].to_numpy(),
                                   np.zeros(len(out)))

    w_opt, p_phys, pehi_s, eta_cal = [], [], [], []
    for i in range(len(out)):
        w = optimal_irrigation_depth(float(w_ref[i]), float(out["et0"][i]),
                                     float(out["rainfall"][i]),
                                     float(out["theta_surface"][i]),
                                     float(out["theta_deep"][i]), cfg)
        w_opt.append(w)

        if "p_actual" in out.columns and "w_actual" in out.columns:
            hp = pehi(float(out["p_actual"][i]), float(out["w_actual"][i]), cfg)
        else:
            hp = 1.0
        pehi_s.append(hp)
        eta = calibrate_efficiency(hp, cfg)
        eta_cal.append(eta)
        p_phys.append(pump_power_kw(w, eta, cfg))

    out["etc"] = etc
    out["w_ref"] = w_ref
    out["w_irr_optimal"] = w_opt
    out["pehi"] = pehi_s
    out["eta_calibrated"] = eta_cal
    out["p_physical"] = p_phys
    return out