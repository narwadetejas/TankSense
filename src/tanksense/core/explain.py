"""Plain-language alert explanation generator (PRD Section 8.8)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

from tanksense.core.detect import Alert
from tanksense.core.floor import Floor
from tanksense.core.locate import LocalisationDetail


@dataclass(frozen=True)
class AlertExplanation:
    """Structured explanation attached to every TankSense alert."""

    alert_day: int
    statistic: float
    threshold: float
    c_before: float
    c_after: float
    z_rise: float
    floor_window_summary: str
    top_sensors: List[Tuple[str, int, float]]
    headline: str
    detail_bullets: List[str]


def build_explanation(
    alert: Optional[Alert],
    c_before: float,
    c_after: float,
    loss_lpd: float,
    loc_detail: LocalisationDetail,
    sample_floor: Optional[Floor],
    calib_days: int = 15,
) -> AlertExplanation:
    """Create a human-readable alert explanation for engineers and judges."""
    if alert is None:
        return AlertExplanation(
            alert_day=-1,
            statistic=0.0,
            threshold=0.0,
            c_before=c_before,
            c_after=c_after,
            z_rise=0.0,
            floor_window_summary="No alert triggered; zone remains within calibration baseline.",
            top_sensors=loc_detail.sensor_contributions[:3],
            headline="No new leak detected above the configured false-alarm threshold.",
            detail_bullets=[
                f"Pressure-normalised leak index C stayed stable near {c_before:.4f}.",
                f"Calibration baseline spanned days 1 to {calib_days}.",
            ],
        )

    top_node, _, top_conf = loc_detail.top_nodes[0] if loc_detail.top_nodes else (-1, 0.0, 0.0)
    top_sens = loc_detail.sensor_contributions[0] if loc_detail.sensor_contributions else ("N/A", -1, 0.0)
    pct_change = ((c_after - c_before) / max(abs(c_before), 1e-6)) * 100.0
    days_post = max(alert.alert_day - calib_days, 1)

    headline = (
        f"Leak index rose {alert.z_score_at_alert:.1f} standard deviations "
        f"(CUSUM {alert.statistic:.2f} > {alert.threshold:.2f}) by day {alert.alert_day}; "
        f"pressure residual is strongest at sensor {top_sens[0]} (node {top_sens[1]}), "
        f"pointing to node {top_node} ({top_conf * 100:.0f}% confidence)."
    )

    floor_txt = (
        f"{sample_floor.date} window {sample_floor.t0.strftime('%H:%M')}–{sample_floor.t1.strftime('%H:%M')} "
        f"(Q={sample_floor.q:.2f} L/s, P={sample_floor.p:.1f} m, saturation={sample_floor.saturation:.2f})"
        if sample_floor is not None
        else "Late-window floor interval unavailable"
    )

    bullets = [
        f"Detected on day {alert.alert_day} ({days_post} days after calibration end) using {alert.method}.",
        f"Estimated pressure-normalised leak index C shifted from {c_before:.4f} to {c_after:.4f} (+{pct_change:.1f}%).",
        f"Estimated excess water loss: {loss_lpd:,.0f} L/day during scheduled supply hours.",
        f"Strongest head-loss jump: {top_sens[0]} (node {top_sens[1]}, +{top_sens[2]:.2f} m).",
        f"Reference floor interval: {floor_txt}.",
    ]

    return AlertExplanation(
        alert_day=alert.alert_day,
        statistic=alert.statistic,
        threshold=alert.threshold,
        c_before=c_before,
        c_after=c_after,
        z_rise=alert.z_score_at_alert,
        floor_window_summary=floor_txt,
        top_sensors=loc_detail.sensor_contributions[:3],
        headline=headline,
        detail_bullets=bullets,
    )
