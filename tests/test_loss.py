"""Unit tests for FAVAD water-loss estimation (PRD Section 12)."""

from __future__ import annotations

import numpy as np

from tanksense import N1_DEFAULT, REF_PRESSURE_M
from tanksense.core.loss import estimate_loss


def test_loss_estimator_within_5pct_on_noiseless_data() -> None:
    supply_seconds = 8 * 3600.0  # 8 hours/day
    ref_leak_lps = 0.9
    c_before = 0.04
    c_leak = ref_leak_lps / (REF_PRESSURE_M ** N1_DEFAULT)
    c_after = c_before + c_leak

    # Pressure fluctuates cleanly between 26 and 32 m
    p_series = np.linspace(26.0, 32.0, 96)
    true_loss_lpd = float(np.mean(c_leak * (p_series ** N1_DEFAULT)) * supply_seconds)

    est, lo, hi = estimate_loss(
        c_before=c_before,
        c_after=c_after,
        pressure_series=p_series,
        supply_seconds=supply_seconds,
        n1=N1_DEFAULT,
        c_before_samples=np.full(15, c_before),
        c_after_samples=np.full(20, c_after),
    )
    rel_err = abs(est - true_loss_lpd) / true_loss_lpd
    assert rel_err < 0.05
    assert lo <= est <= hi
