"""Bonus: Pressure-management recommendations using FAVAD leakage law."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from tanksense import N1_DEFAULT


@dataclass(frozen=True)
class PressureRecommendation:
    """Actionable PRV pressure-reduction recommendation for a zone."""

    current_mean_head_m: float
    recommended_head_m: float
    reduction_pct: float
    estimated_daily_savings_l: float
    min_sensor_head_est_m: float
    summary: str


def recommend_pressure_management(
    current_inlet_head_m: float,
    min_sensor_pressure_m: float,
    estimated_leak_loss_lpd: float,
    target_min_service_m: float = 12.0,
    max_reduction_pct: float = 20.0,
    n1: float = N1_DEFAULT,
) -> PressureRecommendation:
    """Estimate potential water savings from reducing excess inlet head via a PRV.

    Preserves at least ``target_min_service_m`` at the lowest-pressure sensor node.
    """
    headroom_m = max(min_sensor_pressure_m - target_min_service_m, 0.0)
    max_allowed_drop = current_inlet_head_m * (max_reduction_pct / 100.0)
    safe_drop_m = min(headroom_m * 0.8, max_allowed_drop)

    if safe_drop_m < 0.5 or estimated_leak_loss_lpd <= 0.0 or current_inlet_head_m <= 1.0:
        return PressureRecommendation(
            current_mean_head_m=round(current_inlet_head_m, 1),
            recommended_head_m=round(current_inlet_head_m, 1),
            reduction_pct=0.0,
            estimated_daily_savings_l=0.0,
            min_sensor_head_est_m=round(min_sensor_pressure_m, 1),
            summary="No safe head reduction available without risking minimum service pressure (12 m).",
        )

    new_head = current_inlet_head_m - safe_drop_m
    ratio = new_head / current_inlet_head_m
    red_pct = (1.0 - ratio) * 100.0
    # FAVAD leakage reduction: Q_new / Q_old = (P_new / P_old)^N1
    savings_frac = 1.0 - float(np.clip(ratio ** n1, 0.0, 1.0))
    savings_lpd = estimated_leak_loss_lpd * savings_frac
    est_min_sensor = max(min_sensor_pressure_m - safe_drop_m, target_min_service_m)

    summary = (
        f"Throttle inlet PRV from {current_inlet_head_m:.1f} m to {new_head:.1f} m "
        f"(-{red_pct:.1f}%) to save ~{savings_lpd:,.0f} L/day while keeping "
        f"tail-end pressure >= {est_min_sensor:.1f} m."
    )
    return PressureRecommendation(
        current_mean_head_m=round(current_inlet_head_m, 1),
        recommended_head_m=round(new_head, 1),
        reduction_pct=round(red_pct, 1),
        estimated_daily_savings_l=round(savings_lpd, 0),
        min_sensor_head_est_m=round(est_min_sensor, 1),
        summary=summary,
    )
