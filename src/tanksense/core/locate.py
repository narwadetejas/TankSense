"""Sensitivity-matrix leak localisation on a distribution network graph (PRD Section 8.6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tanksense import CALIB_DAYS_DEFAULT
from tanksense.sim.network import (
    TreeNetwork,
    build_tree_from_dataframes,
    compute_sensitivity_matrix,
)


@dataclass(frozen=True)
class LocalisationDetail:
    """Rich localisation result including node scores and sensor contributions."""

    top_nodes: List[Tuple[int, float, float]]  # (node_id, rss_score, confidence)
    all_node_scores: Dict[int, float]  # node_id -> rss_score
    all_node_conf: Dict[int, float]  # node_id -> confidence [0, 1]
    all_node_alpha: Dict[int, float]  # node_id -> estimated leak flow scale (L/s)
    residual_vector: Dict[str, float]  # sensor_id -> mean head-loss residual (m)
    sensor_contributions: List[Tuple[str, int, float]]  # (sensor_id, node_id, residual_m) sorted desc


def estimate_baseline_sensitivity(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    sensors_df: pd.DataFrame,
    mean_inlet_flow_lps: float,
    mean_inlet_head_m: float = 30.0,
    delta_q: float = 1.0,
) -> Tuple[np.ndarray, TreeNetwork]:
    """Build head-loss sensitivity matrix S from canonical network tables and observed flow.

    Uses only observable data (network topology, edge resistance, household counts,
    mean inlet flow & head during calibration), never simulator ground truth.
    """
    net = build_tree_from_dataframes(nodes_df, edges_df, sensors_df)
    hh = net.households.astype(float)
    total_hh = float(hh.sum())
    if total_hh > 0:
        base_demand = mean_inlet_flow_lps * (hh / total_hh)
    else:
        base_demand = np.zeros(net.n_nodes, dtype=float)
        if net.n_nodes > 1:
            base_demand[1:] = mean_inlet_flow_lps / float(net.n_nodes - 1)
    base_demand[0] = 0.0
    sens = compute_sensitivity_matrix(net, base_demand, h0=mean_inlet_head_m, delta_q=delta_q)
    return sens, net


def locate_detailed(
    head_loss_df: pd.DataFrame,
    sensitivity: np.ndarray,
    sensors_df: pd.DataFrame,
    calib_days: int = CALIB_DAYS_DEFAULT,
    alert_day: int = 16,
) -> LocalisationDetail:
    """Rank candidate leak nodes by sensitivity-matrix residual matching.

    For each candidate node j:
      alpha_j = max((r . s_j) / (s_j . s_j), 0)
      score_j = ||r - alpha_j * s_j||^2
    Lower score = better match. Relative confidence via softmax of negative normalised scores.
    """
    sens_sorted = sensors_df.sort_values("sensor_id")
    sensor_ids = sens_sorted["sensor_id"].astype(str).tolist()
    sensor_nodes = sens_sorted["node_id"].astype(int).tolist()

    if head_loss_df.empty or len(sensor_ids) == 0:
        return LocalisationDetail([], {}, {}, {}, {}, [])

    hl_clean = head_loss_df.copy()
    for sid in sensor_ids:
        if sid not in hl_clean.columns:
            hl_clean[sid] = 0.0
    cal_mask = hl_clean["day_index"] <= calib_days
    post_mask = hl_clean["day_index"] >= alert_day
    if not post_mask.any():
        post_mask = hl_clean["day_index"] > calib_days

    r_vec = np.zeros(len(sensor_ids), dtype=float)
    for idx, sid in enumerate(sensor_ids):
        before = hl_clean.loc[cal_mask, sid].dropna()
        after = hl_clean.loc[post_mask, sid].dropna()
        if len(before) and len(after):
            r_vec[idx] = float(after.mean() - before.mean())

    n_nodes = sensitivity.shape[1]
    rss_scores: Dict[int, float] = {}
    alphas: Dict[int, float] = {}
    r_norm_sq = float(np.dot(r_vec, r_vec))

    for j in range(1, n_nodes):
        s_j = sensitivity[:, j]
        denom = float(np.dot(s_j, s_j))
        if denom <= 1e-12:
            alpha_j = 0.0
            score_j = r_norm_sq
        else:
            alpha_j = max(float(np.dot(r_vec, s_j)) / denom, 0.0)
            diff = r_vec - alpha_j * s_j
            score_j = float(np.dot(diff, diff))
        rss_scores[j] = score_j
        alphas[j] = alpha_j

    # Softmax over negative normalised scores for crisp interpretable confidences
    node_list = sorted(rss_scores.keys())
    raw_arr = np.array([rss_scores[j] for j in node_list], dtype=float)
    scale = max(float(np.std(raw_arr)), max(r_norm_sq * 0.05, 1e-4))
    logits = -(raw_arr - np.min(raw_arr)) / scale
    exp_v = np.exp(np.clip(logits * 1.5, -30.0, 0.0))
    confs_arr = exp_v / np.sum(exp_v)
    conf_map = {j: float(c) for j, c in zip(node_list, confs_arr, strict=True)}

    ranked = sorted(node_list, key=lambda j: (rss_scores[j], -alphas[j]))
    top_nodes = [(int(j), float(rss_scores[j]), float(conf_map[j])) for j in ranked[:3]]

    resid_dict = {sid: float(r_vec[i]) for i, sid in enumerate(sensor_ids)}
    sensor_contribs = sorted(
        [(sensor_ids[i], int(sensor_nodes[i]), float(r_vec[i])) for i in range(len(sensor_ids))],
        key=lambda x: x[2],
        reverse=True,
    )

    return LocalisationDetail(
        top_nodes=top_nodes,
        all_node_scores=rss_scores,
        all_node_conf=conf_map,
        all_node_alpha=alphas,
        residual_vector=resid_dict,
        sensor_contributions=sensor_contribs,
    )


def locate(
    head_loss_df: pd.DataFrame,
    sensitivity: np.ndarray,
    calib_days: int = CALIB_DAYS_DEFAULT,
    alert_day: int = 16,
) -> List[Tuple[int, float, float]]:
    """Canonical PRD Section 11 signature: return top 3 (node_id, score, confidence)."""
    sensor_cols = sorted(c for c in head_loss_df.columns if c not in {"day_index", "date"})
    dummy_sensors = pd.DataFrame({"sensor_id": sensor_cols, "node_id": list(range(1, len(sensor_cols) + 1))})
    detail = locate_detailed(head_loss_df, sensitivity, dummy_sensors, calib_days=calib_days, alert_day=alert_day)
    return detail.top_nodes
