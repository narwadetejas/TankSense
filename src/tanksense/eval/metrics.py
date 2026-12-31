"""Evaluation metrics for TankSense vs MNF baseline (PRD Section 9.3)."""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import networkx as nx
import numpy as np
import pandas as pd

from tanksense.io.schema import ZoneDataset
from tanksense.sim.network import build_tree_from_dataframes


def build_zone_graph(ds: ZoneDataset) -> nx.Graph:
    """Build undirected NetworkX graph for hop-distance localisation error."""
    net = build_tree_from_dataframes(ds.network_nodes, ds.network_edges, ds.sensors)
    return net.graph


def hop_distance(graph: nx.Graph, u: int, v: int) -> int:
    """Shortest path hop distance between two nodes."""
    try:
        return int(nx.shortest_path_length(graph, source=int(u), target=int(v)))
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return 99


def pick_threshold_for_far(
    leak_free_scores: Sequence[float],
    target_far: float = 0.05,
) -> float:
    """Select smallest threshold such that false-alarm rate on leak-free scenarios <= target_far.

    Matches PRD Section 9.2: identical procedure for TankSense and MNF.
    """
    scores = np.sort(np.asarray(leak_free_scores, dtype=float))
    n = len(scores)
    if n == 0:
        return 0.0
    max_fp = int(np.floor(target_far * n + 1e-9))
    if max_fp >= n:
        return float(scores[0] - 1e-6)
    # Threshold strictly above the (n - max_fp)-th smallest score guarantees <= max_fp alarms
    cutoff_idx = n - max_fp - 1
    return float(scores[cutoff_idx] + 1e-6)


def compute_roc_curve(
    leak_scores: Sequence[float],
    leak_free_scores: Sequence[float],
    n_points: int = 120,
) -> Dict[str, List[float]]:
    """Compute recall vs false-alarm rate curve across thresholds."""
    ls = np.asarray(leak_scores, dtype=float)
    ns = np.asarray(leak_free_scores, dtype=float)
    all_s = np.concatenate([ls, ns]) if (len(ls) or len(ns)) else np.array([0.0])
    lo, hi = float(np.min(all_s)) - 0.1, float(np.max(all_s)) + 0.1
    thrs = np.linspace(lo, hi, n_points)
    fars = [float(np.mean(ns > t)) if len(ns) else 0.0 for t in thrs]
    recs = [float(np.mean(ls > t)) if len(ls) else 0.0 for t in thrs]
    return {"thresholds": [float(t) for t in thrs], "far": fars, "recall": recs}


def aggregate_metrics(
    rows: Sequence[Dict[str, object]],
    prefix: str,
    window_days: int = 10,
) -> Dict[str, object]:
    """Compute PRD Section 9.3 metrics overall and by leak size for one method."""
    df = pd.DataFrame(list(rows))
    if df.empty:
        return {"overall": {}, "by_size": {}}

    def _subset_metrics(sub: pd.DataFrame, is_overall: bool = False) -> Dict[str, Optional[float]]:
        leak_df = sub[sub["has_leak"]]
        free_df = sub[~sub["has_leak"]]

        # Recall: share of leak scenarios alerted within `window_days` of leak start
        if len(leak_df):
            alerted = leak_df[f"{prefix}_alert_day"].to_numpy(dtype=float)
            start = leak_df["leak_start_day"].to_numpy(dtype=float)
            tp_within = (alerted > 0) & (alerted >= start) & ((alerted - start) <= window_days)
            tp_any = (alerted > 0) & (alerted >= start)
            recall = float(np.mean(tp_within))
            recall_any = float(np.mean(tp_any))
            delays = alerted[tp_any] - start[tp_any]
            median_delay = float(np.median(delays)) if len(delays) else None
        else:
            recall = None
            recall_any = None
            median_delay = None
            tp_within = np.array([], dtype=bool)
            tp_any = np.array([], dtype=bool)

        # False alarm rate on leak-free scenarios
        if len(free_df):
            fp = (free_df[f"{prefix}_alert_day"].to_numpy(dtype=float) > 0).sum()
            far = float(fp / len(free_df))
        else:
            fp = 0
            far = None

        # Precision across leak & leak-free (true alerts / all alerts)
        n_tp = int(np.sum(tp_any)) if len(leak_df) else 0
        n_early_leak_fp = int(
            np.sum(
                (leak_df[f"{prefix}_alert_day"].to_numpy(dtype=float) > 0)
                & (leak_df[f"{prefix}_alert_day"].to_numpy(dtype=float) < leak_df["leak_start_day"].to_numpy(dtype=float))
            )
        ) if len(leak_df) else 0
        total_alerts = n_tp + n_early_leak_fp + int(fp)
        precision = float(n_tp / total_alerts) if total_alerts > 0 else 0.0

        # Localisation metrics (evaluated on leak scenarios with a true post-start alert)
        if len(leak_df):
            det_sub = leak_df[tp_any]
            # Also track all-leak localisation (regardless of alert threshold) as diagnostic
            top1_all = float(np.mean(leak_df[f"{prefix}_top1_within1"].to_numpy(dtype=float)))
            top3_all = float(np.mean(leak_df[f"{prefix}_top3_within1"].to_numpy(dtype=float)))
            hops_all = float(np.mean(leak_df[f"{prefix}_hop_err"].to_numpy(dtype=float)))
            if len(det_sub):
                top1 = float(np.mean(det_sub[f"{prefix}_top1_within1"].to_numpy(dtype=float)))
                top3 = float(np.mean(det_sub[f"{prefix}_top3_within1"].to_numpy(dtype=float)))
                hops = float(np.mean(det_sub[f"{prefix}_hop_err"].to_numpy(dtype=float)))
                loss_est = det_sub[f"{prefix}_loss_lpd"].to_numpy(dtype=float)
                loss_true = det_sub["true_extra_loss_l_per_day"].to_numpy(dtype=float)
                valid_l = loss_true > 0
                if valid_l.any():
                    ape = np.abs(loss_est[valid_l] - loss_true[valid_l]) / loss_true[valid_l] * 100.0
                    loss_mape = float(np.median(ape))
                else:
                    loss_mape = None
            else:
                top1 = top3 = hops = loss_mape = None
        else:
            top1 = top3 = hops = loss_mape = None
            top1_all = top3_all = hops_all = None

        out: Dict[str, Optional[float]] = {
            "n_leak": int(len(leak_df)),
            "n_free": int(len(free_df)),
            "recall_10d": recall,
            "recall_any": recall_any,
            "precision": precision if is_overall else None,
            "far": far if is_overall else None,
            "median_delay_days": median_delay,
            "top1_within1": top1,
            "top3_within1": top3,
            "mean_hop_error": hops,
            "top1_within1_all": top1_all,
            "top3_within1_all": top3_all,
            "mean_hop_error_all": hops_all,
            "loss_median_ape_pct": loss_mape,
        }
        return out

    by_size: Dict[str, Dict[str, Optional[float]]] = {}
    for sz in ["small", "medium", "large"]:
        sub = df[df["size_class"] == sz]
        if len(sub):
            by_size[sz] = _subset_metrics(sub, is_overall=False)

    return {
        "overall": _subset_metrics(df, is_overall=True),
        "by_size": by_size,
    }
