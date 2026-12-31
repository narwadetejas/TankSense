"""End-to-end TankSense + MNF analysis pipeline for a single canonical zone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from tanksense import CALIB_DAYS_DEFAULT, N1_DEFAULT, STEP_SECONDS
from tanksense.core.baseline_mnf import BaselineResult, mnf_baseline
from tanksense.core.detect import (
    Alert,
    compute_cusum_series,
    compute_daily_head_loss_df,
    compute_rolling_z_series,
    compute_variant_signals,
    detect,
    max_post_calib_score,
)
from tanksense.core.explain import AlertExplanation, build_explanation
from tanksense.core.floor import Floor, find_floor
from tanksense.core.leak_index import daily_leak_index_df
from tanksense.core.locate import LocalisationDetail, estimate_baseline_sensitivity, locate_detailed
from tanksense.core.loss import estimate_zone_loss_from_daily
from tanksense.core.pressure_mgmt import PressureRecommendation, recommend_pressure_management
from tanksense.core.windows import Window, slice_windows
from tanksense.io.schema import ZoneDataset


@dataclass
class ZoneAnalysis:
    """Complete analysis outputs for one zone (used by evaluation and dashboard)."""

    zone_id: str
    windows: List[Window]
    floors: List[Floor]
    daily_df: pd.DataFrame
    head_loss_df: pd.DataFrame
    signals: Dict[str, np.ndarray]
    variant_scores: Dict[str, float]  # max post-calib statistic for each variant
    chosen_variant: str
    chosen_method: str
    chosen_stat_series: np.ndarray
    chosen_threshold: float
    alert: Optional[Alert]
    loc_detail: LocalisationDetail
    loss_l_per_day: float
    loss_low_l_per_day: float
    loss_high_l_per_day: float
    c_before: float
    c_after: float
    explanation: AlertExplanation
    pressure_rec: PressureRecommendation
    baseline: BaselineResult
    supply_seconds_per_day: float


def _variant_to_signal_and_method(variant: str) -> tuple[str, str]:
    mapping = {
        "floor_zscore": ("floor_c", "zscore"),
        "floor_cusum": ("floor_c", "cusum"),
        "variant_a_reg_cusum": ("variant_a_reg", "cusum"),
        "variant_b_resid_cusum": ("variant_b_resid", "cusum"),
        "variant_c_combined_cusum": ("variant_c_combined", "cusum"),
        "variant_d_multisensor_cusum": ("variant_d_multisensor", "cusum"),
    }
    if variant not in mapping:
        raise ValueError(f"Unknown variant '{variant}'. Expected one of {sorted(mapping)}")
    return mapping[variant]


def extract_zone_features(
    dataset: ZoneDataset,
    calib_days: int = CALIB_DAYS_DEFAULT,
    n1: float = N1_DEFAULT,
    mnf_thr: float = 2.0,
) -> Dict[str, object]:
    """Compute reusable per-zone windows, floors, signals, head loss, and baseline MNF."""
    windows = slice_windows(dataset.flow, dataset.schedule, dataset.pressure)
    floors = [find_floor(w) for w in windows]
    daily_df = daily_leak_index_df(floors, n1=n1)
    head_loss_df = compute_daily_head_loss_df(windows)
    signals = compute_variant_signals(
        windows=windows,
        floors=floors,
        daily_df=daily_df,
        head_loss_df=head_loss_df,
        calib_days=calib_days,
        n1=n1,
    )
    baseline = mnf_baseline(
        flow_df=dataset.flow,
        schedule_df=dataset.schedule,
        windows=windows,
        sensors_df=dataset.sensors,
        calib_days=calib_days,
        thr=mnf_thr,
    )
    supply_p = np.concatenate([w.inlet_pressure for w in windows]) if windows else np.array([])
    n_days = max(len(daily_df), 1)
    supply_sec_day = float(sum(len(w.flow) for w in windows) * STEP_SECONDS / n_days)

    return {
        "windows": windows,
        "floors": floors,
        "daily_df": daily_df,
        "head_loss_df": head_loss_df,
        "signals": signals,
        "baseline": baseline,
        "supply_p": supply_p,
        "supply_sec_day": supply_sec_day,
    }


def analyze_zone(
    dataset: ZoneDataset,
    variant: str = "variant_d_multisensor_cusum",
    threshold: float = 5.0,
    mnf_threshold: float = 2.0,
    calib_days: int = CALIB_DAYS_DEFAULT,
    n1: float = N1_DEFAULT,
    drift_k: float = 0.5,
) -> ZoneAnalysis:
    """Run the full TankSense + MNF analysis pipeline on one ZoneDataset."""
    feats = extract_zone_features(dataset, calib_days=calib_days, n1=n1, mnf_thr=mnf_threshold)
    windows: List[Window] = feats["windows"]  # type: ignore[assignment]
    floors: List[Floor] = feats["floors"]  # type: ignore[assignment]
    daily_df: pd.DataFrame = feats["daily_df"]  # type: ignore[assignment]
    head_loss_df: pd.DataFrame = feats["head_loss_df"]  # type: ignore[assignment]
    signals: Dict[str, np.ndarray] = feats["signals"]  # type: ignore[assignment]
    baseline: BaselineResult = feats["baseline"]  # type: ignore[assignment]
    supply_p: np.ndarray = feats["supply_p"]  # type: ignore[assignment]
    supply_sec_day: float = feats["supply_sec_day"]  # type: ignore[assignment]

    variant_names = [
        "floor_zscore",
        "floor_cusum",
        "variant_a_reg_cusum",
        "variant_b_resid_cusum",
        "variant_c_combined_cusum",
        "variant_d_multisensor_cusum",
    ]
    variant_scores: Dict[str, float] = {}
    for vn in variant_names:
        sig_k, det_m = _variant_to_signal_and_method(vn)
        variant_scores[vn] = max_post_calib_score(
            signals[sig_k], calib_days=calib_days, method=det_m, drift_k=drift_k
        )

    sig_key, method = _variant_to_signal_and_method(variant)
    chosen_sig = signals[sig_key]
    if method == "cusum":
        stat_series, _, _, _ = compute_cusum_series(chosen_sig, calib_days=calib_days, drift_k=drift_k)
    else:
        stat_series, _, _ = compute_rolling_z_series(chosen_sig, calib_days=calib_days)

    alert = detect(chosen_sig, calib_days=calib_days, method=method, thr=threshold, drift_k=drift_k)

    # Estimate baseline sensitivity using ONLY observed calibration flow & head
    cal_daily = daily_df[daily_df["day_index"] <= calib_days]
    mean_q_cal = float(cal_daily["window_mean_q"].mean()) if len(cal_daily) else 10.0
    mean_h0_cal = float(cal_daily["window_mean_p"].mean()) if len(cal_daily) else 30.0
    sens, _ = estimate_baseline_sensitivity(
        dataset.network_nodes,
        dataset.network_edges,
        dataset.sensors,
        mean_inlet_flow_lps=mean_q_cal,
        mean_inlet_head_m=mean_h0_cal,
    )

    loc_day = alert.alert_day if alert is not None else calib_days + 1
    loc_detail = locate_detailed(
        head_loss_df=head_loss_df,
        sensitivity=sens,
        sensors_df=dataset.sensors,
        calib_days=calib_days,
        alert_day=loc_day,
    )

    # Loss estimate uses the pressure-normalised leak index C_hat from floor estimator
    # (or regression slope C if variant_a_reg is chosen, both have physical units L/(s*m^N1))
    loss_daily = daily_df.copy()
    loss_col = "c_hat"
    if variant == "variant_a_reg_cusum":
        loss_daily["c_reg"] = signals["variant_a_reg"]
        loss_col = "c_reg"

    loss_pt, loss_lo, loss_hi, c_before, c_after = estimate_zone_loss_from_daily(
        daily_df=loss_daily,
        pressure_supply=supply_p,
        calib_days=calib_days,
        alert_day=alert.alert_day if alert is not None else None,
        c_col=loss_col,
        n1=n1,
        supply_seconds_per_day=supply_sec_day,
        n_days_total=max(len(daily_df), 1),
    )

    sample_floor = None
    if alert is not None:
        alert_floors = [f for f in floors if f.day_index == alert.alert_day]
        sample_floor = alert_floors[0] if alert_floors else None
    elif floors:
        sample_floor = floors[-1]

    explanation = build_explanation(
        alert=alert,
        c_before=c_before,
        c_after=c_after,
        loss_lpd=loss_pt,
        loc_detail=loc_detail,
        sample_floor=sample_floor,
        calib_days=calib_days,
    )

    # Bonus: pressure-management recommendation
    sensor_means = []
    for w in windows:
        for arr in w.sensor_pressures.values():
            v = np.nanmean(arr)
            if np.isfinite(v):
                sensor_means.append(float(v))
    min_sensor_p = float(np.percentile(sensor_means, 5)) if sensor_means else 15.0
    pressure_rec = recommend_pressure_management(
        current_inlet_head_m=mean_h0_cal,
        min_sensor_pressure_m=min_sensor_p,
        estimated_leak_loss_lpd=loss_pt,
        n1=n1,
    )

    return ZoneAnalysis(
        zone_id=dataset.zone_id,
        windows=windows,
        floors=floors,
        daily_df=daily_df,
        head_loss_df=head_loss_df,
        signals=signals,
        variant_scores=variant_scores,
        chosen_variant=variant,
        chosen_method=method,
        chosen_stat_series=stat_series,
        chosen_threshold=threshold,
        alert=alert,
        loc_detail=loc_detail,
        loss_l_per_day=loss_pt,
        loss_low_l_per_day=loss_lo,
        loss_high_l_per_day=loss_hi,
        c_before=c_before,
        c_after=c_after,
        explanation=explanation,
        pressure_rec=pressure_rec,
        baseline=baseline,
        supply_seconds_per_day=supply_sec_day,
    )
