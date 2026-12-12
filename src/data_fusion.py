"""
data_fusion.py
==============
Multi-source perception layer for an agricultural micro-grid.

The system ingests four asynchronous streams that arrive at different sampling
rates and with different failure modes:

    * soil moisture sensors   (15 min, drift + dropouts)
    * micro-weather station   (10 min, sensor spikes)
    * pump smart meters       (1 min, electrical noise)
    * external APIs           (hourly forecast + time-of-use tariff)

This module aligns them onto a common timestamp grid, repairs physically
impossible values, and standardises units so downstream models see a single
fused table.

Design notes
------------
* Alignment is *interpolation for continuous signals* (temperature, moisture,
  irradiance) and *zero-order hold for step signals* (tariff, pump on/off).
  Interpolating a tariff would fabricate prices that never existed.
* Outlier handling is a two-stage rule: a physical plausibility window followed
  by a sliding-median repair, so a single bad sample cannot distort the trend.
* Every rejected sample is logged, because the audit trail is what makes the
  fused dataset defensible when someone asks "why is this point missing".

Author: Yihan Yu (https://github.com/isletsea)
License: MIT
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


# Physical plausibility windows: (low, high). Anything outside is treated as a
# sensor fault rather than a real event.
PHYSICAL_RANGES: dict[str, tuple[float, float]] = {
    "theta_surface": (0.00, 0.50),   # m3/m3
    "theta_deep": (0.00, 0.55),
    "t_air": (-30.0, 55.0),          # degC
    "rh": (0.0, 100.0),              # %
    "ghi": (0.0, 1400.0),            # W/m2
    "wind": (0.0, 40.0),             # m/s
    "rain": (0.0, 200.0),            # mm/h
    "p_pump": (0.0, 500.0),          # kW
    "price": (-1.0, 10.0),           # currency/kWh
}

STEP_SIGNALS = {"price", "pump_on"}


@dataclass
class FusionReport:
    """Audit trail produced by one fusion run."""

    target_freq: str
    n_target: int
    repaired: dict[str, int] = field(default_factory=dict)
    filled: dict[str, int] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [f"grid={self.target_freq}  rows={self.n_target}"]
        for k in sorted(self.repaired):
            lines.append(f"  {k}: repaired={self.repaired[k]}  gap-filled={self.filled.get(k, 0)}")
        return "\n".join(lines)


def _resample(series: pd.Series, freq: str, is_step: bool) -> pd.Series:
    """Align one series onto the target grid."""
    s = series.sort_index()
    if is_step:
        return s.resample(freq).ffill()
    return s.resample(freq).interpolate(method="time").ffill().bfill()


def _flag_outliers(s: pd.Series, low: float, high: float) -> pd.Series:
    """True where the sample is physically implausible."""
    return (s < low) | (s > high) | s.isna()


def _repair(s: pd.Series, mask: pd.Series, window: int = 5) -> pd.Series:
    """Replace flagged samples with a local median of the valid neighbours."""
    out = s.copy()
    rolling_med = s.mask(mask).rolling(window, center=True, min_periods=1).median()
    out[mask] = rolling_med[mask]
    return out.interpolate(method="time").ffill().bfill()


def fuse_streams(streams: dict[str, pd.Series], freq: str = "1h",
                 window: int = 5) -> tuple[pd.DataFrame, FusionReport]:
    """Fuse heterogeneous sensor streams into one table.

    Parameters
    ----------
    streams : mapping of column name -> Series indexed by timestamp.
    freq : target sampling interval ("1h" for daily-scale modelling).
    window : half-width of the median repair filter, in samples.

    Returns
    -------
    (fused dataframe, FusionReport)
    """
    if not streams:
        raise ValueError("no streams supplied")

    fused = pd.DataFrame(index=pd.DatetimeIndex([], name="timestamp"))
    report = FusionReport(target_freq=freq, n_target=0)

    for name, series in streams.items():
        is_step = name in STEP_SIGNALS
        raw = series.sort_index().astype(float)

        # 1) clean the raw stream *before* resampling: a single bad sample on a
        #    1-min meter would otherwise be averaged away and never reported.
        if name in PHYSICAL_RANGES:
            low, high = PHYSICAL_RANGES[name]
            mask = _flag_outliers(raw, low, high)
            n_bad = int(mask.sum())
            report.repaired[name] = n_bad
            if n_bad:
                raw = _repair(raw, mask, window=window)

        # 2) resample onto the common grid
        aligned = _resample(raw, freq, is_step)

        if name in PHYSICAL_RANGES:
            low, high = PHYSICAL_RANGES[name]
            report.filled[name] = int(aligned.isna().sum())
            aligned = aligned.clip(low, high)

        fused = fused.join(aligned.rename(name), how="outer")

    fused = fused.sort_index()
    report.n_target = len(fused)
    return fused, report


def standardise_units(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise units so the model sees kW, mm/h, degC and 0-1 humidity."""
    out = df.copy()
    if "rh" in out:
        out["rh"] = np.where(out["rh"] > 1.5, out["rh"] / 100.0, out["rh"])
    if "ghi" in out:
        out["ghi"] = out["ghi"].clip(lower=0.0)
    if "price" in out:
        out["price"] = out["price"].clip(lower=0.0)
    return out


def quality_score(df: pd.DataFrame) -> dict[str, float]:
    """Simple completeness / plausibility score per column (0-1)."""
    scores: dict[str, float] = {}
    for col in df.columns:
        completeness = 1.0 - float(df[col].isna().mean())
        if col in PHYSICAL_RANGES:
            low, high = PHYSICAL_RANGES[col]
            plausibility = float(df[col].between(low, high).mean())
        else:
            plausibility = 1.0
        scores[col] = round(completeness * plausibility, 4)
    return scores