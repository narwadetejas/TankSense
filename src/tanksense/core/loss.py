"""FAVAD pressure-normalised water loss estimation with bootstrap confidence interval."""

from __future__ import annotations

from typing import Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from tanksense import CALIB_DAYS_DEFAULT, N1_DEFAULT, STEP_SECONDS


def estimate_loss(
    c_before: float,
    c_after: float,
    pressure_series: Sequence[float] | np.ndarray,
    supply_seconds: float,
    n1: float = N1_DEFAULT,
    c_before_samples: Optional[np.ndarray] = None,
    c_after_samples: Optional[np.ndarray] = None,
    n_boot: int = 500,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Estimate daily extra water loss (L/day) with a 90% bootstrap interval.

    Formula (PRD Section 8.7):
      loss_L_per_day = (C_after - C_before) * mean(P^N1 over supply steps) * supply_seconds_per_day
    """
    p_arr = np.asarray(pressure_series, dtype=float)
    p_valid = p_arr[np.isfinite(p_arr) & (p_arr > 0.0)]
    if len(p_valid) == 0:
        return 0.0, 0.0, 0.0

    mean_p_n1 = float(np.mean(p_valid ** n1))
    delta_c = max(float(c_after - c_before), 0.0)
    point = delta_c * mean_p_n1 * float(supply_seconds)

    if c_before_samples is not None and c_after_samples is not None:
        cb = np.asarray(c_before_samples, dtype=float)
        ca = np.asarray(c_after_samples, dtype=float)
        cb = cb[np.isfinite(cb)]
        ca = ca[np.isfinite(ca)]
        if len(cb) >= 2 and len(ca) >= 2:
            rng = np.random.default_rng(seed)
            b_idx = rng.integers(0, len(cb), size=(n_boot, len(cb)))
            a_idx = rng.integers(0, len(ca), size=(n_boot, len(ca)))
            boot_dc = np.maximum(ca[a_idx].mean(axis=1) - cb[b_idx].mean(axis=1), 0.0)
            boot_loss = boot_dc * mean_p_n1 * float(supply_seconds)
            low = min(float(np.percentile(boot_loss, 5)), point)
            high = max(float(np.percentile(boot_loss, 95)), point)
            return point, low, high

    # Analytic fallback +-15% when sample arrays aren't passed
    return point, point * 0.85, point * 1.15


def estimate_zone_loss_from_daily(
    daily_df: pd.DataFrame,
    pressure_supply: np.ndarray,
    calib_days: int = CALIB_DAYS_DEFAULT,
    alert_day: Optional[int] = None,
    c_col: str = "c_hat",
    n1: float = N1_DEFAULT,
    supply_seconds_per_day: Optional[float] = None,
    n_days_total: int = 40,
) -> Tuple[float, float, float, float, float]:
    """Convenience wrapper returning (point, low, high, c_before, c_after)."""
    if daily_df.empty or c_col not in daily_df.columns:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    before = daily_df.loc[daily_df["day_index"] <= calib_days, c_col].dropna().to_numpy(dtype=float)
    start_after = alert_day if alert_day is not None else calib_days + 1
    after = daily_df.loc[daily_df["day_index"] >= start_after, c_col].dropna().to_numpy(dtype=float)

    if len(before) == 0 or len(after) == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0

    # Use trimmed mean (median-robust) to avoid a single outlier day skewing loss
    c_before = float(np.median(before))
    c_after = float(np.median(after))

    if supply_seconds_per_day is None:
        supply_seconds_per_day = float(np.sum(np.isfinite(pressure_supply) & (pressure_supply > 0.0))) * (
            STEP_SECONDS / float(max(n_days_total, 1))
        )

    point, low, high = estimate_loss(
        c_before=c_before,
        c_after=c_after,
        pressure_series=pressure_supply,
        supply_seconds=supply_seconds_per_day,
        n1=n1,
        c_before_samples=before,
        c_after_samples=after,
    )
    return point, low, high, c_before, c_after


def build_inspection_table(records: Sequence[dict]) -> pd.DataFrame:
    """Aggregate detected zone/node alerts into a loss-ranked maintenance crew dispatch list."""
    if not records:
        return pd.DataFrame(
            columns=[
                "rank",
                "zone_id",
                "priority_node",
                "backup_nodes",
                "confidence",
                "loss_l_per_day",
                "loss_low_l_per_day",
                "loss_high_l_per_day",
                "alert_day",
                "days_since_alert",
                "recommended_action",
            ]
        )
    df = pd.DataFrame(list(records)).sort_values("loss_l_per_day", ascending=False).reset_index(drop=True)
    df.insert(0, "rank", np.arange(1, len(df) + 1))
    return df
