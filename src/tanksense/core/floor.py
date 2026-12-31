"""Tank-aware minimum-flow floor finder with saturation scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tanksense.core.windows import Window


@dataclass(frozen=True)
class Floor:
    """Extracted minimum stable flow interval inside the late portion of a supply window."""

    zone_id: str
    date: str
    day_index: int
    window_idx: int
    is_morning: bool
    q: float  # mean flow (L/s) over minimum rolling interval
    p: float  # mean inlet pressure (m) over minimum rolling interval
    t0: pd.Timestamp  # start timestamp of floor interval
    t1: pd.Timestamp  # end timestamp of floor interval
    saturation: float  # [0, 1] higher = flatter tail = tanks mostly closed
    slope_lps_per_hr: float
    tail_cv: float
    window_mean_q: float
    window_mean_p: float
    duration_minutes: float
    start_jitter_min: float


def _interpolate_nans(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, dtype=float)
    if s.isna().all():
        return np.zeros(len(arr), dtype=float)
    return s.interpolate(method="linear", limit_direction="both").to_numpy(dtype=float)


def find_floor(window: Window, frac_start: float = 0.3, roll: int = 6) -> Floor:
    """Locate the tank-aware minimum flow interval inside the later (1 - frac_start) of a window.

    Parameters
    ----------
    window:
        Sliced supply window.
    frac_start:
        Fraction of the window skipped to bypass the initial tank-filling surge (default 0.3 -> later 70%).
    roll:
        Rolling mean window width in 5-minute steps (default 6 = 30 minutes).
    """
    flow_raw = window.flow
    pres_raw = window.inlet_pressure
    n = len(flow_raw)
    if n == 0:
        raise ValueError("Cannot find floor on an empty window.")

    flow_clean = _interpolate_nans(flow_raw)
    pres_clean = _interpolate_nans(pres_raw)

    # Late portion of window
    start_idx = min(int(np.floor(n * frac_start)), max(n - roll, 0))
    eff_roll = min(roll, n - start_idx)
    eff_roll = max(eff_roll, 1)

    late_flow = flow_clean[start_idx:]
    late_pres = pres_clean[start_idx:]

    # 30-min (roll-step) rolling means
    kernel = np.ones(eff_roll, dtype=float) / float(eff_roll)
    roll_q = np.convolve(late_flow, kernel, mode="valid")
    roll_p = np.convolve(late_pres, kernel, mode="valid")

    best_rel = int(np.argmin(roll_q))
    q_floor = float(roll_q[best_rel])
    p_floor = float(roll_p[best_rel])

    i0 = start_idx + best_rel
    i1 = min(i0 + eff_roll - 1, n - 1)
    t0 = pd.Timestamp(window.timestamps[i0])
    t1 = pd.Timestamp(window.timestamps[i1]) + pd.Timedelta(minutes=5)

    # Saturation score from the last 30 min (eff_roll steps) of the window:
    # low slope and low coefficient of variation => float valves mostly closed
    tail_len = min(max(roll, 6), n)
    tail_q = flow_clean[-tail_len:]
    tail_mean = max(float(np.mean(tail_q)), 1e-6)
    tail_std = float(np.std(tail_q))
    cv = tail_std / tail_mean

    x_hr = np.arange(tail_len, dtype=float) * (5.0 / 60.0)
    if tail_len >= 2:
        slope = float(np.polyfit(x_hr, tail_q, 1)[0])  # L/s per hour
    else:
        slope = 0.0

    # Smooth normalized flatness metric in (0, 1]
    norm_slope = abs(slope) / max(tail_mean, 0.5)
    saturation = float(np.exp(-2.0 * norm_slope - 3.0 * cv))
    saturation = float(np.clip(saturation, 0.05, 1.0))

    return Floor(
        zone_id=window.zone_id,
        date=window.date,
        day_index=window.day_index,
        window_idx=window.window_idx,
        is_morning=window.is_morning,
        q=q_floor,
        p=p_floor,
        t0=t0,
        t1=t1,
        saturation=saturation,
        slope_lps_per_hr=slope,
        tail_cv=cv,
        window_mean_q=float(np.mean(flow_clean)),
        window_mean_p=float(np.mean(pres_clean)),
        duration_minutes=window.duration_minutes,
        start_jitter_min=window.start_jitter_min,
    )
