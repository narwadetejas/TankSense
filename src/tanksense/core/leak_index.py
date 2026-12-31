"""Pressure-normalised leak index C_hat = Q_floor / P_floor^N1."""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

from tanksense import N1_DEFAULT
from tanksense.core.floor import Floor


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    if len(values) == 0:
        return float("nan")
    if len(values) == 1:
        return float(values[0])
    w = np.maximum(weights, 1e-9)
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = w[order]
    cum = np.cumsum(w_sorted) / np.sum(w_sorted)
    idx = int(np.searchsorted(cum, 0.5))
    idx = min(idx, len(v_sorted) - 1)
    return float(v_sorted[idx])


def window_leak_index(floor: Floor, n1: float = N1_DEFAULT) -> float:
    """Compute pressure-normalised orifice leak index C_hat for one window floor."""
    if floor.p <= 0.1 or np.isnan(floor.q) or np.isnan(floor.p):
        return float("nan")
    return float(floor.q / (floor.p ** n1))


def leak_index(floors: Sequence[Floor], n1: float = N1_DEFAULT) -> float:
    """Compute daily leak index as saturation-weighted median of window C_hat values."""
    vals: List[float] = []
    wts: List[float] = []
    for f in floors:
        c_val = window_leak_index(f, n1=n1)
        if np.isfinite(c_val):
            vals.append(c_val)
            wts.append(f.saturation)
    if not vals:
        return float("nan")
    return _weighted_median(np.array(vals, dtype=float), np.array(wts, dtype=float))


def daily_leak_index_df(floors: Sequence[Floor], n1: float = N1_DEFAULT) -> pd.DataFrame:
    """Aggregate per-window Floor objects into a daily leak-index DataFrame."""
    if not floors:
        return pd.DataFrame(
            columns=[
                "day_index",
                "date",
                "c_hat",
                "q_floor_mean",
                "p_floor_mean",
                "saturation_mean",
                "window_mean_q",
                "window_mean_p",
                "n_windows",
            ]
        )

    grouped = {}
    for f in floors:
        grouped.setdefault(f.day_index, []).append(f)

    rows = []
    for day_idx in sorted(grouped):
        fls = grouped[day_idx]
        c_day = leak_index(fls, n1=n1)
        rows.append(
            {
                "day_index": int(day_idx),
                "date": fls[0].date,
                "c_hat": c_day,
                "q_floor_mean": float(np.mean([x.q for x in fls])),
                "p_floor_mean": float(np.mean([x.p for x in fls])),
                "saturation_mean": float(np.mean([x.saturation for x in fls])),
                "window_mean_q": float(np.mean([x.window_mean_q for x in fls])),
                "window_mean_p": float(np.mean([x.window_mean_p for x in fls])),
                "n_windows": len(fls),
            }
        )
    return pd.DataFrame(rows)
