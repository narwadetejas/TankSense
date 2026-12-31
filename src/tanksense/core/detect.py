"""Change-point detectors and Section 8.5 fallback/enhanced feature builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from tanksense import CALIB_DAYS_DEFAULT, N1_DEFAULT
from tanksense.core.floor import Floor
from tanksense.core.windows import Window


@dataclass(frozen=True)
class Alert:
    """Alert emitted when a detector statistic crosses its threshold."""

    alert_day: int  # 1-indexed day number
    statistic: float
    threshold: float
    method: str
    z_score_at_alert: float


def compute_cusum_series(
    values: np.ndarray,
    calib_days: int = CALIB_DAYS_DEFAULT,
    drift_k: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Compute one-sided standardized CUSUM statistic starting after calibration.

    Returns (cusum_series, z_series, mu_calib, sigma_calib).
    """
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    c_len = min(calib_days, max(n - 1, 1))
    calib = arr[:c_len]
    valid = calib[np.isfinite(calib)]
    if len(valid) < 2:
        mu = float(np.nanmean(calib)) if len(valid) else 0.0
        sigma = 1e-6
    else:
        mu = float(np.mean(valid))
        sigma = max(float(np.std(valid, ddof=1)), 1e-6)

    # Robust floor on sigma to avoid pathological division when noise is near zero
    scale_floor = max(abs(mu) * 0.005, 1e-6)
    sigma = max(sigma, scale_floor)

    z = np.where(np.isfinite(arr), (arr - mu) / sigma, 0.0)
    cusum = np.zeros(n, dtype=float)
    # Only accumulate starting on day calib_days + 1 (index calib_days)
    for i in range(c_len, n):
        cusum[i] = max(0.0, cusum[i - 1] + z[i] - drift_k)
    return cusum, z, mu, sigma


def compute_rolling_z_series(
    values: np.ndarray,
    calib_days: int = CALIB_DAYS_DEFAULT,
    roll_days: int = 3,
) -> Tuple[np.ndarray, float, float]:
    """Compute rolling-mean z-score relative to the calibration period."""
    arr = np.asarray(values, dtype=float)
    s = pd.Series(arr, dtype=float)
    # Fill tiny gaps only for rolling calculation
    s_filled = s.interpolate(limit_direction="both").fillna(0.0)
    roll = s_filled.rolling(roll_days, min_periods=1).mean().to_numpy(dtype=float)

    c_len = min(calib_days, max(len(arr) - 1, 1))
    calib = arr[:c_len]
    valid = calib[np.isfinite(calib)]
    mu = float(np.mean(valid)) if len(valid) else 0.0
    sigma = float(np.std(valid, ddof=1)) if len(valid) >= 2 else 1e-6
    scale_floor = max(abs(mu) * 0.005, 1e-6)
    sigma = max(sigma, scale_floor)

    z_roll = (roll - mu) / sigma
    return z_roll, mu, sigma


def detect(
    series: Sequence[float] | np.ndarray | pd.Series,
    calib_days: int = CALIB_DAYS_DEFAULT,
    method: str = "cusum",
    thr: float = 5.0,
    drift_k: float = 0.5,
    roll_days: int = 3,
) -> Optional[Alert]:
    """Run change-point detection on a daily signal. Alerts only fire from day calib_days + 1."""
    arr = np.asarray(series, dtype=float)
    if len(arr) <= calib_days:
        return None

    if method == "cusum":
        stat, z, _, _ = compute_cusum_series(arr, calib_days=calib_days, drift_k=drift_k)
    elif method == "zscore":
        stat, _, _ = compute_rolling_z_series(arr, calib_days=calib_days, roll_days=roll_days)
        z = stat
    else:
        raise ValueError(f"Unknown detector method: {method}")

    for idx in range(calib_days, len(stat)):
        if stat[idx] > thr:
            return Alert(
                alert_day=idx + 1,  # 1-indexed
                statistic=float(stat[idx]),
                threshold=float(thr),
                method=method,
                z_score_at_alert=float(z[idx]),
            )
    return None


def max_post_calib_score(
    series: Sequence[float] | np.ndarray,
    calib_days: int = CALIB_DAYS_DEFAULT,
    method: str = "cusum",
    drift_k: float = 0.5,
    roll_days: int = 3,
) -> float:
    """Return peak detector statistic from day calib_days + 1 onward (for ROC / threshold tuning)."""
    arr = np.asarray(series, dtype=float)
    if len(arr) <= calib_days:
        return 0.0
    if method == "cusum":
        stat, _, _, _ = compute_cusum_series(arr, calib_days=calib_days, drift_k=drift_k)
    elif method == "zscore":
        stat, _, _ = compute_rolling_z_series(arr, calib_days=calib_days, roll_days=roll_days)
    else:
        raise ValueError(f"Unknown detector method: {method}")
    return float(np.max(stat[calib_days:]))


def _interp_1d(arr: np.ndarray) -> np.ndarray:
    s = pd.Series(arr, dtype=float)
    if s.isna().all():
        return np.zeros(len(arr), dtype=float)
    return s.interpolate(limit_direction="both").to_numpy(dtype=float)


def compute_daily_head_loss_df(windows: Sequence[Window]) -> pd.DataFrame:
    """Compute window-mean head loss (inlet P - sensor P) per sensor, aggregated daily."""
    if not windows:
        return pd.DataFrame()
    sensor_ids = sorted(windows[0].sensor_pressures.keys())
    rows = []
    by_day: Dict[int, List[Window]] = {}
    for w in windows:
        by_day.setdefault(w.day_index, []).append(w)

    for day_idx in sorted(by_day):
        ws = by_day[day_idx]
        rec: Dict[str, object] = {"day_index": int(day_idx), "date": ws[0].date}
        for sid in sensor_ids:
            hls = []
            for w in ws:
                inlet = _interp_1d(w.inlet_pressure)
                sp = _interp_1d(w.sensor_pressures[sid])
                mask = np.isfinite(inlet) & np.isfinite(sp)
                if mask.any():
                    hls.append(float(np.mean(inlet[mask] - sp[mask])))
            rec[sid] = float(np.mean(hls)) if hls else float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def compute_daily_pressure_residual_signal(
    head_loss_df: pd.DataFrame,
    daily_floor_df: pd.DataFrame,
    calib_days: int = CALIB_DAYS_DEFAULT,
) -> np.ndarray:
    """Build a flow-normalised multi-sensor head-loss residual signal.

    During calibration days, each sensor's daily head loss scales closely with
    window-mean Q^2 (Darcy/pipe resistance law). Uses exact analytical Leave-One-Day-Out
    CV residuals on calibration days for unbiased variance estimation.
    """
    sensor_cols = [c for c in head_loss_df.columns if c not in {"day_index", "date"}]
    n_days = len(head_loss_df)
    if not sensor_cols or n_days == 0:
        return np.zeros(n_days, dtype=float)

    hl = head_loss_df[sensor_cols].to_numpy(dtype=float)
    hl = pd.DataFrame(hl).interpolate(limit_direction="both").fillna(0.0).to_numpy(dtype=float)

    q_day = daily_floor_df["window_mean_q"].to_numpy(dtype=float)
    q2 = (q_day ** 2)[:, None]

    c_len = min(calib_days, max(n_days - 1, 1))
    x_tr = q2[:c_len]
    xm = x_tr.mean(axis=0)
    xc_all = q2 - xm
    xc_tr = x_tr - xm
    inv_gram = np.linalg.inv(xc_tr.T @ xc_tr + 10.0 * np.eye(1))
    h_diag = np.sum((xc_tr @ inv_gram) * xc_tr, axis=1) + 1.0 / max(float(c_len), 1.0)

    z_mat = np.zeros_like(hl)
    for j in range(hl.shape[1]):
        y_tr = hl[:c_len, j]
        ym = float(y_tr.mean())
        w = inv_gram @ (xc_tr.T @ (y_tr - ym))
        pred_all = ym + xc_all @ w
        resid = hl[:, j] - pred_all
        if c_len >= 3:
            resid[:c_len] = resid[:c_len] / np.maximum(1.0 - h_diag, 0.1)
        mu = float(np.mean(resid[:c_len]))
        sd = max(float(np.std(resid[:c_len], ddof=1)), 0.05)
        z_mat[:, j] = (resid - mu) / sd

    # Positive head-loss residual summary: mean of top-2 sensors + mean raw head-loss z
    raw_hl_z = np.zeros_like(hl)
    for j in range(hl.shape[1]):
        mu_r = float(np.mean(hl[:c_len, j]))
        sd_r = max(float(np.std(hl[:c_len, j], ddof=1)), 0.08)
        raw_hl_z[:, j] = (hl[:, j] - mu_r) / sd_r

    pos_sorted = np.sort(z_mat, axis=1)[:, -2:]
    raw_sorted = np.sort(raw_hl_z, axis=1)[:, -2:]
    return 0.65 * np.mean(pos_sorted, axis=1) + 0.35 * np.mean(raw_sorted, axis=1)


def compute_variant_signals(
    windows: Sequence[Window],
    floors: Sequence[Floor],
    daily_df: pd.DataFrame,
    head_loss_df: pd.DataFrame,
    calib_days: int = CALIB_DAYS_DEFAULT,
    n1: float = N1_DEFAULT,
) -> Dict[str, np.ndarray]:
    """Compute daily detection signals for TankSense v1 and all Section 8.5 variants.

    Keys returned:
      - ``floor_c``: Tank-aware floor leak index C_hat (primary v1 signal)
      - ``variant_a_reg``: Late-window pressure-flow regression slope / C_eff (Section 8.5 A)
      - ``variant_b_resid``: Ridge residual model predicting window-mean flow (Section 8.5 B)
      - ``variant_c_combined``: Fused z-scores of A, B, and floor C_hat (Section 8.5 C)
      - ``variant_d_multisensor``: Variant C fused with multi-sensor head-loss residual (Section 8.5 D)
      - ``pressure_resid``: Standalone multi-sensor head-loss residual z-signal
    """
    n_days = len(daily_df)
    c_len = min(calib_days, max(n_days - 1, 1))
    day_to_pos = {int(d): i for i, d in enumerate(daily_df["day_index"].tolist())}

    # 1) Base floor C_hat
    floor_c = daily_df["c_hat"].to_numpy(dtype=float)

    # 2) Variant A: Pressure-flow regression across late-window points (pooled per day)
    #    Q = alpha + C * P^N1; also compute pressure-normalised late-window median Q/P^N1
    #    because within a single day P is nearly constant, we use a rolling Ridge fit with
    #    prior intercept from calibration days' pooled regression (stable & physical).
    day_p_n1: List[np.ndarray] = [[] for _ in range(n_days)]
    day_q_late: List[np.ndarray] = [[] for _ in range(n_days)]
    for w in windows:
        pos = day_to_pos.get(w.day_index)
        if pos is None:
            continue
        fq = _interp_1d(w.flow)
        fp = _interp_1d(w.inlet_pressure)
        s0 = min(int(len(fq) * 0.55), max(len(fq) - 6, 0))
        q_tail = fq[s0:]
        p_tail = np.maximum(fp[s0:], 0.1) ** n1
        # Use lower half of tail flows (closest to closed-valve steady state)
        q_med = float(np.nanpercentile(q_tail, 35))
        keep = q_tail <= q_med + 1e-6
        if keep.any():
            day_q_late[pos].append(q_tail[keep])
            day_p_n1[pos].append(p_tail[keep])

    # Pool calibration days to fit intercept (direct use) and baseline C slope
    x_cal = np.concatenate([np.concatenate(day_p_n1[i]) for i in range(c_len) if day_p_n1[i]])
    y_cal = np.concatenate([np.concatenate(day_q_late[i]) for i in range(c_len) if day_q_late[i]])
    if len(x_cal) >= 5 and np.std(x_cal) > 1e-6:
        reg_a = Ridge(alpha=5.0).fit(x_cal[:, None], y_cal)
        alpha_direct = float(max(reg_a.intercept_, 0.0))
    else:
        alpha_direct = 0.0

    variant_a = np.zeros(n_days, dtype=float)
    for i in range(n_days):
        if day_q_late[i]:
            xi = np.concatenate(day_p_n1[i])
            yi = np.concatenate(day_q_late[i])
            # Estimate C_day = mean((Q_tail - direct_use_intercept) / P^N1)
            variant_a[i] = float(np.median((yi - alpha_direct) / np.maximum(xi, 1.0)))
        else:
            variant_a[i] = np.nan
    variant_a = pd.Series(variant_a).interpolate(limit_direction="both").to_numpy(dtype=float)

    # 3) Variant B: Residual model trained on leak-free calibration windows
    #    Predict window-mean flow from [P_mean^N1, duration_min, is_morning, start_jitter_min]
    win_rows = []
    for f in floors:
        win_rows.append(
            {
                "day_index": f.day_index,
                "p_n1": max(f.window_mean_p, 0.1) ** n1,
                "p_sqrt": np.sqrt(max(f.window_mean_p, 0.1)),
                "duration": f.duration_minutes,
                "is_morning": 1.0 if f.is_morning else 0.0,
                "jitter": f.start_jitter_min,
                "q_mean": f.window_mean_q,
                "q_floor": f.q,
            }
        )
    wdf = pd.DataFrame(win_rows)
    feat_cols = ["p_n1", "p_sqrt", "duration", "is_morning", "jitter"]
    cal_mask = (wdf["day_index"] <= calib_days).to_numpy()
    x_all = wdf[feat_cols].to_numpy(dtype=float)
    x_cal_b = x_all[cal_mask]
    xm_b = x_cal_b.mean(axis=0)
    xc_cal_b = x_cal_b - xm_b
    xc_all_b = x_all - xm_b
    inv_gram_b = np.linalg.inv(xc_cal_b.T @ xc_cal_b + 25.0 * np.eye(len(feat_cols)))
    h_diag_b = np.sum((xc_cal_b @ inv_gram_b) * xc_cal_b, axis=1) + 1.0 / max(float(len(x_cal_b)), 1.0)

    y_mean_all = wdf["q_mean"].to_numpy(dtype=float)
    y_floor_all = wdf["q_floor"].to_numpy(dtype=float)
    ym_mean = float(y_mean_all[cal_mask].mean())
    ym_floor = float(y_floor_all[cal_mask].mean())
    w_mean = inv_gram_b @ (xc_cal_b.T @ (y_mean_all[cal_mask] - ym_mean))
    w_floor = inv_gram_b @ (xc_cal_b.T @ (y_floor_all[cal_mask] - ym_floor))

    resid_mean = y_mean_all - (ym_mean + xc_all_b @ w_mean)
    resid_floor = y_floor_all - (ym_floor + xc_all_b @ w_floor)
    # Exact analytical Leave-One-Out inflation for unbiased calibration residual variance
    resid_mean[cal_mask] = resid_mean[cal_mask] / np.maximum(1.0 - h_diag_b, 0.1)
    resid_floor[cal_mask] = resid_floor[cal_mask] / np.maximum(1.0 - h_diag_b, 0.1)

    wdf["resid_comb"] = 0.80 * resid_floor + 0.20 * resid_mean
    b_daily = wdf.groupby("day_index")["resid_comb"].mean()
    variant_b = np.array([float(b_daily.get(d, np.nan)) for d in daily_df["day_index"].tolist()])
    variant_b = pd.Series(variant_b).interpolate(limit_direction="both").to_numpy(dtype=float)

    # 4) Standardize each signal against calibration period
    def _z(sig: np.ndarray) -> np.ndarray:
        mu = float(np.nanmean(sig[:c_len]))
        sd = float(np.nanstd(sig[:c_len], ddof=1))
        sd = max(sd, max(abs(mu) * 0.005, 1e-6))
        return np.where(np.isfinite(sig), (sig - mu) / sd, 0.0)

    z_floor = _z(floor_c)
    z_a = _z(variant_a)
    z_b = _z(variant_b)

    # Variant C: fuse A + B (+ floor C stability)
    variant_c = 0.45 * z_a + 0.40 * z_b + 0.15 * z_floor

    # Variant D: fuse Variant C with multi-sensor pressure residual evidence
    pressure_resid = compute_daily_pressure_residual_signal(
        head_loss_df=head_loss_df, daily_floor_df=daily_df, calib_days=calib_days
    )
    variant_d = 0.55 * variant_c + 0.45 * pressure_resid

    return {
        "floor_c": floor_c,
        "variant_a_reg": variant_a,
        "variant_b_resid": variant_b,
        "variant_c_combined": variant_c,
        "variant_d_multisensor": variant_d,
        "pressure_resid": pressure_resid,
        "alpha_direct_lps": np.array([alpha_direct], dtype=float),
    }
