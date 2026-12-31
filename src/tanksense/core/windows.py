"""Supply window slicing from schedule tables or automatic flow-threshold inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Window:
    """One scheduled (or inferred) water supply window."""

    zone_id: str
    date: str  # YYYY-MM-DD
    day_index: int  # 1-indexed day number within the scenario
    window_idx: int  # 0 = morning (or first window), 1 = evening (or second)
    start: pd.Timestamp
    end: pd.Timestamp
    timestamps: pd.DatetimeIndex
    flow: np.ndarray  # inlet_flow_lps during window (may contain NaN)
    inlet_pressure: np.ndarray  # INLET pressure_m during window (may contain NaN)
    sensor_pressures: Dict[str, np.ndarray]  # sensor_id -> pressure_m array
    is_morning: bool
    scheduled_start_minute: int
    duration_minutes: float
    start_jitter_min: float


def _infer_schedule_from_flow(flow_df: pd.DataFrame) -> pd.DataFrame:
    """Infer supply windows as contiguous runs where flow > 5% of daily max."""
    df = flow_df.sort_values("timestamp").copy()
    df["date"] = pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m-%d")
    zone_id = str(df["zone_id"].iloc[0]) if len(df) else "ZONE"

    rows = []
    for date_str, grp in df.groupby("date", sort=True):
        vals = grp["inlet_flow_lps"].to_numpy(dtype=float)
        ts = pd.to_datetime(grp["timestamp"]).to_numpy()
        valid = np.nan_to_num(vals, nan=0.0)
        dmax = float(valid.max()) if len(valid) else 0.0
        if dmax <= 0.0:
            continue
        active = valid > 0.05 * dmax
        in_run = False
        start_i = 0
        for i, flag in enumerate(active):
            if flag and not in_run:
                in_run = True
                start_i = i
            elif not flag and in_run:
                in_run = False
                if i - start_i >= 6:  # at least 30 minutes
                    rows.append(
                        {
                            "zone_id": zone_id,
                            "date": date_str,
                            "window_start": pd.Timestamp(ts[start_i]),
                            "window_end": pd.Timestamp(ts[i]),
                        }
                    )
        if in_run and len(active) - start_i >= 6:
            rows.append(
                {
                    "zone_id": zone_id,
                    "date": date_str,
                    "window_start": pd.Timestamp(ts[start_i]),
                    "window_end": pd.Timestamp(ts[-1]) + pd.Timedelta(minutes=5),
                }
            )
    return pd.DataFrame(rows)


def slice_windows(
    flow_df: pd.DataFrame,
    schedule_df: Optional[pd.DataFrame] = None,
    pressure_df: Optional[pd.DataFrame] = None,
) -> List[Window]:
    """Slice a zone's time series into supply Window objects.

    If ``schedule_df`` is None or empty, infers windows as contiguous runs where
    inlet flow exceeds 5% of its daily maximum.
    """
    fdf = flow_df.sort_values("timestamp").copy()
    fdf["timestamp"] = pd.to_datetime(fdf["timestamp"])
    zone_id = str(fdf["zone_id"].iloc[0]) if len(fdf) else "ZONE"

    if schedule_df is None or len(schedule_df) == 0:
        sdf = _infer_schedule_from_flow(fdf)
    else:
        sdf = schedule_df.copy()
        sdf["window_start"] = pd.to_datetime(sdf["window_start"])
        sdf["window_end"] = pd.to_datetime(sdf["window_end"])
        sdf["date"] = pd.to_datetime(sdf["date"]).dt.strftime("%Y-%m-%d")
        sdf = sdf.sort_values("window_start").reset_index(drop=True)

    # Pivot pressure table into aligned wide frame keyed by timestamp
    inlet_p_series: Optional[pd.Series] = None
    sensor_wide: Dict[str, pd.Series] = {}
    if pressure_df is not None and len(pressure_df) > 0:
        pdf = pressure_df.copy()
        pdf["timestamp"] = pd.to_datetime(pdf["timestamp"])
        piv = pdf.pivot_table(
            index="timestamp", columns="sensor_id", values="pressure_m", aggfunc="mean"
        )
        if "INLET" in piv.columns:
            inlet_p_series = piv["INLET"]
        for col in sorted(c for c in piv.columns if c != "INLET"):
            sensor_wide[str(col)] = piv[col]

    flow_indexed = fdf.set_index("timestamp")["inlet_flow_lps"]
    unique_dates = sorted(fdf["timestamp"].dt.strftime("%Y-%m-%d").unique().tolist())
    day_to_idx = {d: i + 1 for i, d in enumerate(unique_dates)}

    windows: List[Window] = []
    date_counter: Dict[str, int] = {}

    for row in sdf.to_dict(orient="records"):
        w_start = pd.Timestamp(row["window_start"])
        w_end = pd.Timestamp(row["window_end"])
        d_str = str(row["date"])
        w_idx = date_counter.get(d_str, 0)
        date_counter[d_str] = w_idx + 1

        # Half-open slice [window_start, window_end)
        sub_flow = flow_indexed.loc[(flow_indexed.index >= w_start) & (flow_indexed.index < w_end)]
        if len(sub_flow) == 0:
            continue

        ts_idx = pd.DatetimeIndex(sub_flow.index)
        flow_arr = sub_flow.to_numpy(dtype=float)

        if inlet_p_series is not None:
            inlet_arr = inlet_p_series.reindex(ts_idx).to_numpy(dtype=float)
        else:
            inlet_arr = np.full(len(ts_idx), np.nan, dtype=float)

        sp_dict: Dict[str, np.ndarray] = {}
        for sid, ser in sensor_wide.items():
            sp_dict[sid] = ser.reindex(ts_idx).to_numpy(dtype=float)

        start_min = w_start.hour * 60 + w_start.minute
        is_morning = w_start.hour < 13
        nominal_start = 6 * 60 if is_morning else 17 * 60
        jitter = float(start_min - nominal_start)
        dur_min = float((w_end - w_start).total_seconds() / 60.0)

        windows.append(
            Window(
                zone_id=zone_id,
                date=d_str,
                day_index=day_to_idx.get(d_str, len(windows) // 2 + 1),
                window_idx=w_idx,
                start=w_start,
                end=w_end,
                timestamps=ts_idx,
                flow=flow_arr,
                inlet_pressure=inlet_arr,
                sensor_pressures=sp_dict,
                is_morning=is_morning,
                scheduled_start_minute=start_min,
                duration_minutes=dur_min,
                start_jitter_min=jitter,
            )
        )

    return windows
