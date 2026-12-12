"""
demo_quick.py
=============
A 20-second, dependency-light demo of the pipeline that needs no PyTorch:

    1. simulate one irrigation season of asynchronous sensor streams
    2. fuse them onto a common hourly/daily grid  (data_fusion.py)
    3. run the physics baseline                    (physics_model.py)
    4. score the baseline against the metered pump load
    5. write results/fig_demo.png + results/demo_metrics.csv

Run:
    python src/demo_quick.py

The full learning component (multi-task Attention-LSTM + Monte-Carlo Dropout)
lives in src/hybrid_pipeline.py and requires PyTorch.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_fusion import fuse_streams, standardise_units, quality_score  # noqa: E402
from physics_model import (  # noqa: E402
    SiteConfig, et0_hargreaves, growing_degree_days, kc_dynamic,
    pump_power_kw, soil_water_balance, theoretical_irrigation,
    run_physics_baseline,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
SEED = 42


def simulate_season(days: int = 120, cfg: SiteConfig | None = None) -> pd.DataFrame:
    """Synthetic ground truth for one season (weather -> water -> pump load).

    The soil column is integrated forward in time *with irrigation applied*,
    so the water content responds to the pump instead of draining to the
    wilting floor. That coupling is the whole point of the system.
    """
    cfg = cfg or SiteConfig()
    rng = np.random.default_rng(SEED)

    doy = np.arange(1, days + 1) + 90          # start in April
    t_mean = 18 + 8 * np.sin(2 * np.pi * (doy - 120) / 365) + rng.normal(0, 1.2, days)
    t_amp = 5 + 1.5 * np.cos(2 * np.pi * (doy - 140) / 365)
    t_max, t_min = t_mean + t_amp, t_mean - t_amp
    rh = np.clip(45 + 15 * np.sin(2 * np.pi * (doy - 100) / 90) + rng.normal(0, 3, days), 30, 90)
    wind = np.clip(rng.normal(2.5, 0.6, days), 1.2, 4.5)
    rain = np.maximum(0, rng.gamma(2, 5, days) - 6) * (rng.random(days) > 0.15)

    et0 = et0_hargreaves(t_mean, t_max, t_min, doy, cfg.latitude_deg)
    gdd = growing_degree_days(t_mean)
    kc = kc_dynamic(np.arange(days), gdd)
    etc = kc * et0

    # slow efficiency degradation over the season
    eta_actual = np.clip(cfg.eta_rated * (1 - np.linspace(0, 0.15, days))
                         + rng.normal(0, 0.01, days), 0.4, cfg.eta_rated)

    theta_s = np.zeros(days)
    theta_d = np.zeros(days)
    w_ref = np.zeros(days)
    w_actual = np.zeros(days)
    p_actual = np.zeros(days)
    theta_s[0], theta_d[0] = 0.28, 0.30

    for t in range(days):
        deficit_mm = max(0.0, (cfg.theta_surface_opt - theta_s[t - 1 if t else 0])) * cfg.root_depth_mm
        w_ref[t] = max(0.0, etc[t] - rain[t] + deficit_mm)

        # operators do not apply exactly the recommended depth
        w_actual[t] = max(0.0, w_ref[t]
                          * (1 + 0.15 * np.sin(2 * np.pi * t / 20))
                          * (1 + rng.normal(0, 0.08)))
        p_actual[t] = pump_power_kw(w_actual[t], eta_actual[t], cfg)

        if t == 0:
            continue
        # irrigation and rain recharge the surface layer, ET draws it down
        d_theta = (rain[t] + w_actual[t] - etc[t]) / cfg.root_depth_mm
        theta_s[t] = np.clip(theta_s[t - 1] + d_theta, 0.15, 0.40)
        inflow = cfg.lambda_perc * max(0.0, theta_s[t - 1] - cfg.fc_surface)
        theta_d[t] = np.clip(theta_d[t - 1] + inflow - 0.002, 0.18, 0.42)

    return pd.DataFrame({
        "timestamp": pd.date_range("2023-04-01", periods=days, freq="D"),
        "t_mean": t_mean, "t_max": t_max, "t_min": t_min,
        "rh": rh, "wind": wind, "rain": rain,
        "et0": et0, "gdd": gdd, "kc": kc, "etc": etc,
        "theta_surface": theta_s, "theta_deep": theta_d,
        "w_ref": w_ref, "w_actual": w_actual,
        "eta_actual": eta_actual, "p_actual": p_actual,
    })


def to_asynchronous_streams(truth: pd.DataFrame) -> dict[str, pd.Series]:
    """Turn the clean truth table into the messy streams a site would deliver."""
    rng = np.random.default_rng(SEED + 1)
    streams: dict[str, pd.Series] = {}

    # soil probes: every 15 min, occasional dropout and a stuck-sensor spike
    soil_idx = pd.date_range(truth.timestamp.iloc[0], periods=len(truth) * 24 * 4, freq="15min")
    theta_s = np.interp(np.linspace(0, len(truth) - 1, len(soil_idx)),
                        np.arange(len(truth)), truth.theta_surface.to_numpy())
    theta_s = theta_s + rng.normal(0, 0.002, len(soil_idx))
    theta_s[rng.choice(len(soil_idx), 12, replace=False)] = np.nan
    theta_s[rng.choice(len(soil_idx), 4, replace=False)] = 0.93      # implausible
    streams["theta_surface"] = pd.Series(theta_s, index=soil_idx)

    # deeper probe at 30 min
    theta_d = np.interp(np.linspace(0, len(truth) - 1, len(soil_idx)),
                        np.arange(len(truth)), truth.theta_deep.to_numpy())
    theta_d = theta_d + rng.normal(0, 0.002, len(soil_idx))
    theta_d[rng.choice(len(soil_idx), 9, replace=False)] = np.nan
    streams["theta_deep"] = pd.Series(theta_d, index=soil_idx)

    # weather station: every 10 min
    wx_idx = pd.date_range(truth.timestamp.iloc[0], periods=len(truth) * 24 * 6, freq="10min")
    t_air = np.interp(np.linspace(0, len(truth) - 1, len(wx_idx)),
                      np.arange(len(truth)), truth.t_mean.to_numpy()) + rng.normal(0, 0.4, len(wx_idx))
    t_air[rng.choice(len(wx_idx), 3, replace=False)] = 99.0          # implausible
    streams["t_air"] = pd.Series(t_air, index=wx_idx)

    # tipping-bucket rain gauge, same logger as the weather station
    rain = np.interp(np.linspace(0, len(truth) - 1, len(wx_idx)),
                     np.arange(len(truth)), truth.rain.to_numpy()) / 6.0
    streams["rain"] = pd.Series(rain, index=wx_idx)

    # pump meter: every 1 min (aggregated on read)
    pm_idx = pd.date_range(truth.timestamp.iloc[0], periods=len(truth) * 24 * 60, freq="1min")
    p_pump = np.interp(np.linspace(0, len(truth) - 1, len(pm_idx)),
                       np.arange(len(truth)), truth.p_actual.to_numpy()) * (1 + rng.normal(0, 0.01, len(pm_idx)))
    p_pump[rng.choice(len(pm_idx), 20, replace=False)] = -5.0        # implausible
    streams["p_pump"] = pd.Series(p_pump, index=pm_idx)

    # tariff API: hourly step signal
    price = np.where(pd.Series(wx_idx).dt.hour.to_numpy() >= 18, 1.05, 0.62)
    streams["price"] = pd.Series(price, index=wx_idx)

    return streams


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    denom = np.where(np.abs(y_true) > 1e-6, np.abs(y_true), np.nan)
    mape = float(np.nanmean(np.abs(err) / denom) * 100)
    return {"mae_kw": round(mae, 3), "rmse_kw": round(rmse, 3),
            "r2": round(1 - ss_res / ss_tot, 4), "mape_pct": round(mape, 2)}


def main() -> None:
    os.makedirs(RESULTS_DIR, exist_ok=True)
    cfg = SiteConfig()

    truth = simulate_season(120, cfg)
    print(f"[1/4] simulated season: {len(truth)} days")

    streams = to_asynchronous_streams(truth)
    fused, report = fuse_streams(streams, freq="6h")
    fused = standardise_units(fused)
    print("[2/4] fused streams")
    print("      " + report.summary().replace("\n", "\n      "))

    daily = fused.resample("1D").agg({
        "theta_surface": "mean", "theta_deep": "mean",
        "t_air": "mean", "p_pump": "mean", "rain": "sum", "price": "mean",
    }).dropna()
    print(f"[3/4] daily aggregate: {len(daily)} rows | quality "
          f"{min(quality_score(daily).values()):.2f}")

    # rebuild the physics inputs that the fusion layer cannot invent
    daily["et0"] = et0_hargreaves(daily.t_air, daily.t_air + 5,
                                  daily.t_air - 5, np.arange(1, len(daily) + 1) + 90,
                                  cfg.latitude_deg)
    daily["gdd"] = growing_degree_days(daily.t_air)
    daily["rain"] = daily["rain"].clip(lower=0)
    base = run_physics_baseline(daily.rename(columns={"rain": "rainfall"}), cfg)

    n = min(len(base), len(truth))
    sc = metrics(truth.p_actual.to_numpy()[:n], base.p_physical.to_numpy()[:n])
    print(f"[4/4] physics baseline vs metered load: {sc}")

    pd.DataFrame([sc]).to_csv(os.path.join(RESULTS_DIR, "demo_metrics.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    idx = pd.to_datetime(truth.timestamp)[:n]
    ax[0].plot(idx, truth.p_actual[:n], lw=1.4, label="metered pump load")
    ax[0].plot(idx, base.p_physical[:n], lw=1.2, ls="--", label="physics baseline")
    ax[0].set_ylabel("power (kW)")
    ax[0].legend(frameon=False)
    ax[0].set_title(f"Physics baseline tracking (MAE {sc['mae_kw']} kW, R² {sc['r2']})")

    ax[1].plot(idx, truth.theta_surface[:n], lw=1.2, label="surface")
    ax[1].plot(idx, truth.theta_deep[:n], lw=1.2, label="deep")
    ax[1].axhline(cfg.theta_surface_opt, ls=":", c="grey", lw=1)
    ax[1].set_ylabel("volumetric water content")
    ax[1].set_xlabel("date")
    ax[1].legend(frameon=False)

    fig.tight_layout()
    out = os.path.join(RESULTS_DIR, "fig_demo.png")
    fig.savefig(out, dpi=180)
    print(f"      saved -> {out}")


if __name__ == "__main__":
    main()