"""Household roof/sump tank filling model with float-valve closure."""

from __future__ import annotations

import numpy as np


def sample_window_deficits_l(
    rng: np.random.Generator,
    households: np.ndarray,
    is_morning: bool,
) -> np.ndarray:
    """Sample total tank deficit (litres) per node at the start of a supply window.

    Morning per-household deficit ~ N(330, 90) L, evening ~ N(180, 70) L, clipped.
    """
    mean_l = 330.0 if is_morning else 180.0
    std_l = 90.0 if is_morning else 70.0
    per_hh = np.clip(rng.normal(mean_l, std_l, size=len(households)), 40.0, 650.0)
    deficit = per_hh * households
    deficit[0] = 0.0
    return deficit


def compute_tank_fill_rate_lps(
    remaining_deficit_l: np.ndarray,
    households: np.ndarray,
    pressures_m: np.ndarray,
    step_seconds: int,
    fill_k: float = 0.024,
) -> np.ndarray:
    """Compute pressure-dependent tank-filling draw (L/s) per node.

    Each household draws ``fill_k * sqrt(P / 15)`` L/s until its node deficit reaches zero
    (float valve closure). Capped so remaining deficit is not overdrawn in one step.
    """
    max_rate = remaining_deficit_l / float(step_seconds)
    nominal_rate = fill_k * np.sqrt(np.maximum(pressures_m, 0.0) / 15.0) * households
    rate = np.where(remaining_deficit_l > 0.0, np.minimum(nominal_rate, max_rate), 0.0)
    rate[0] = 0.0
    return rate
