"""Frozen conventional Minimum Night Flow (MNF) baseline (PRD Section 7).

Implemented exactly as specified and never tuned to look worse:
- Inside supply hours: 30-min (6-step) rolling mean of inlet flow, daily min = MNF_day.
- Literal 02:00-04:00 variant reported alongside (zero in intermittent systems).
- Detection: 3-day rolling mean z-score against days 1-15 calibration period.
- Loss estimate: (mean MNF after - mean MNF before) * supply_seconds_per_day.
- Localisation: naive rule = sensor node with largest mean pressure drop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

from tanksense import CALIB_DAYS_DEFAULT, STEP_SECONDS
from tanksense.core.detect import Alert, compute_rolling_z_series
from tanksense.core.windows import Window


@dataclass(frozen=True)
class BaselineResult:
    """Outputs of the frozen conventional MNF baseline for one zone."""

    daily_mnf: pd.DataFrame  # columns: day_index, date, mnf_lps, literal_night_lps, z_score, supply_seconds
    alert: Optional[Alert]
    max_stat: float
    loss_l_per_day: float
    top_nodes: List[Tuple[int, float, float]]  # (node_id, pressure_drop_m, confidence)
    literal_night_mean_lps: float


def _interp_1d(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, dtype=float)
    if s.isna().all():
        return np.zeros(len(arr), dtype=float)
    return s.interpolate(limit_direction="both").to_numpy(dtype=float)


def mnf_baseline(
    flow_df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame],
    windows: List[Window],
    sensors_df: pd.DataFrame,
    calib_days: int = CALIB_DAYS_DEFAULT,
    thr: float = 2.0,
    roll_steps: int = 6,
    roll_days: int = 3,
) -> BaselineResult:
    """Run the frozen conventional MNF baseline on one zone."""
    fdf = flow_df.sort_values("timestamp").copy()
    fdf["timestamp"] = pd.to_datetime(fdf["timestamp"])
    fdf["date"] = fdf["timestamp"].dt.strftime("%Y-%m-%d")
    fdf["hour"] = fdf["timestamp"].dt.hour

    # Literal 02:00-04:00 night flow per day
    night_sub = fdf[(fdf["hour"] >= 2) & (fdf["hour"] < 4)]
    night_by_date = night_sub.groupby("date")["inlet_flow_lps"].mean().to_dict()

    # Inside-supply 30-min rolling mean minimum per day
    by_day = {}
    for w in windows:
        by_day.setdefault(w.day_index, []).append(w)

    rows = []
    for day_idx in sorted(by_day):
        ws = by_day[day_idx]
        d_str = ws[0].date
        day_mins = []
        supply_steps = 0
        for w in ws:
            fq = _interp_1d(w.flow)
            supply_steps += len(fq)
            eff_roll = max(1, min(roll_steps, len(fq)))
            kernel = np.ones(eff_roll, dtype=float) / float(eff_roll)
            rm = np.convolve(fq, kernel, mode="valid")
            day_mins.append(float(np.min(rm)))
        mnf_day = float(np.min(day_mins)) if day_mins else 0.0
        lit_val = float(night_by_date.get(d_str, 0.0))
        if not np.isfinite(lit_val):
            lit_val = 0.0
        rows.append(
            {
                "day_index": int(day_idx),
                "date": d_str,
                "mnf_lps": mnf_day,
                "literal_night_lps": lit_val,
                "supply_seconds": float(supply_steps * STEP_SECONDS),
            }
        )

    daily = pd.DataFrame(rows)
    if len(daily) == 0:
        return BaselineResult(
            daily_mnf=daily,
            alert=None,
            max_stat=0.0,
            loss_l_per_day=0.0,
            top_nodes=[],
            literal_night_mean_lps=0.0,
        )

    z_roll, mu, sigma = compute_rolling_z_series(
        daily["mnf_lps"].to_numpy(dtype=float), calib_days=calib_days, roll_days=roll_days
    )
    daily["z_score"] = z_roll

    max_stat = float(np.max(z_roll[calib_days:])) if len(z_roll) > calib_days else 0.0
    alert: Optional[Alert] = None
    for idx in range(calib_days, len(z_roll)):
        if z_roll[idx] > thr:
            alert = Alert(
                alert_day=int(daily["day_index"].iloc[idx]),
                statistic=float(z_roll[idx]),
                threshold=float(thr),
                method="mnf_zscore",
                z_score_at_alert=float(z_roll[idx]),
            )
            break

    # Loss estimate: (mean MNF after - mean MNF before) * supply_seconds_per_day
    supply_sec_day = float(daily["supply_seconds"].mean())
    if alert is not None:
        after_vals = daily.loc[daily["day_index"] >= alert.alert_day, "mnf_lps"]
        before_vals = daily.loc[daily["day_index"] <= calib_days, "mnf_lps"]
        delta_mnf = max(float(after_vals.mean() - before_vals.mean()), 0.0)
        loss_lpd = delta_mnf * supply_sec_day
    else:
        loss_lpd = 0.0

    # Naive localiser: rank sensors by largest pressure drop (before - after)
    ref_day = alert.alert_day if alert is not None else calib_days + 1
    sensor_to_node = dict(
        zip(sensors_df["sensor_id"].astype(str), sensors_df["node_id"].astype(int), strict=True)
    )
    drops = []
    for sid, node_id in sorted(sensor_to_node.items()):
        before_p = []
        after_p = []
        for w in windows:
            if sid not in w.sensor_pressures:
                continue
            p_arr = _interp_1d(w.sensor_pressures[sid])
            p_mean = float(np.nanmean(p_arr))
            if w.day_index <= calib_days:
                before_p.append(p_mean)
            elif w.day_index >= ref_day:
                after_p.append(p_mean)
        if before_p and after_p:
            drop_m = float(np.mean(before_p) - np.mean(after_p))
        else:
            drop_m = 0.0
        drops.append((node_id, drop_m))

    drops.sort(key=lambda x: x[1], reverse=True)
    if drops:
        vals = np.array([d[1] for d in drops], dtype=float)
        # Softmax confidence strictly for ranking comparison
        shifted = vals - np.max(vals)
        exp_v = np.exp(np.clip(shifted * 2.0, -20.0, 0.0))
        confs = exp_v / np.sum(exp_v)
        top_nodes = [
            (int(n), float(d), float(c)) for (n, d), c in zip(drops[:3], confs[:3], strict=True)
        ]
    else:
        top_nodes = []

    return BaselineResult(
        daily_mnf=daily,
        alert=alert,
        max_stat=max_stat,
        loss_l_per_day=loss_lpd,
        top_nodes=top_nodes,
        literal_night_mean_lps=float(daily["literal_night_lps"].mean()),
    )
