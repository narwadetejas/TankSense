"""Unit tests for CUSUM and rolling z-score detectors (PRD Section 12)."""

from __future__ import annotations

import numpy as np

from tanksense.core.detect import detect


def test_cusum_fires_on_step_change() -> None:
    rng = np.random.default_rng(7)
    series = np.concatenate([rng.normal(1.0, 0.05, 15), rng.normal(1.5, 0.05, 25)])
    alert = detect(series, calib_days=15, method="cusum", thr=5.0)
    assert alert is not None
    assert 16 <= alert.alert_day <= 19


def test_cusum_quiet_on_pure_noise() -> None:
    rng = np.random.default_rng(19)
    series = rng.normal(1.0, 0.05, 40)
    alert = detect(series, calib_days=15, method="cusum", thr=6.0)
    assert alert is None


def test_zscore_fires_on_step_change_and_not_during_calib() -> None:
    rng = np.random.default_rng(21)
    series = np.concatenate([rng.normal(1.0, 0.05, 15), rng.normal(1.6, 0.05, 25)])
    alert = detect(series, calib_days=15, method="zscore", thr=3.0)
    assert alert is not None
    assert alert.alert_day >= 16
