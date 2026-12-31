"""End-to-end evaluation harness: validation variant selection + frozen test report.

CLI usage:
    python -m tanksense.eval.run_eval
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from tanksense import CALIB_DAYS_DEFAULT, N1_DEFAULT
from tanksense.core.pipeline import analyze_zone
from tanksense.eval.figures import plot_eval_comparison, plot_roc_curves, plot_three_day_realism
from tanksense.eval.metrics import (
    aggregate_metrics,
    build_zone_graph,
    compute_roc_curve,
    hop_distance,
    pick_threshold_for_far,
)
from tanksense.eval.sensitivity import run_sensitivity_grid
from tanksense.io.loader import load_split

ALL_VARIANTS = [
    "floor_zscore",
    "floor_cusum",
    "variant_a_reg_cusum",
    "variant_b_resid_cusum",
    "variant_c_combined_cusum",
    "variant_d_multisensor_cusum",
]

VARIANT_LABELS = {
    "floor_zscore": "TankSense v1 (Floor C_hat + 3d z-score)",
    "floor_cusum": "TankSense v1 (Floor C_hat + CUSUM)",
    "variant_a_reg_cusum": "Variant A (Pressure-Flow Reg + CUSUM)",
    "variant_b_resid_cusum": "Variant B (Ridge Residual + CUSUM)",
    "variant_c_combined_cusum": "Variant C (Combined A+B+Floor + CUSUM)",
    "variant_d_multisensor_cusum": "Variant D (Multi-Sensor Evidence + CUSUM)",
}


def _collect_scores_on_split(
    datasets: list,
    calib_days: int = CALIB_DAYS_DEFAULT,
    n1: float = N1_DEFAULT,
) -> Tuple[Dict[str, List[float]], Dict[str, List[float]], List[float], List[float]]:
    """Run feature extraction once per scenario and return max post-calib scores."""
    v_leak: Dict[str, List[float]] = {v: [] for v in ALL_VARIANTS}
    v_free: Dict[str, List[float]] = {v: [] for v in ALL_VARIANTS}
    mnf_leak: List[float] = []
    mnf_free: List[float] = []

    for ds in datasets:
        an = analyze_zone(ds, variant="floor_cusum", threshold=999.0, mnf_threshold=999.0, calib_days=calib_days, n1=n1)
        is_leak = bool(ds.metadata.get("has_leak", ds.has_leak))
        for v in ALL_VARIANTS:
            sc = an.variant_scores[v]
            if is_leak:
                v_leak[v].append(sc)
            else:
                v_free[v].append(sc)
        if is_leak:
            mnf_leak.append(an.baseline.max_stat)
        else:
            mnf_free.append(an.baseline.max_stat)
    return v_leak, v_free, mnf_leak, mnf_free


def select_best_variant_on_val(
    val_datasets: list,
    calib_days: int = CALIB_DAYS_DEFAULT,
    target_far: float = 0.05,
) -> Tuple[str, Dict[str, object]]:
    """Compare all Section 8.5 variants fairly on the validation split."""
    v_leak, v_free, mnf_leak, mnf_free = _collect_scores_on_split(val_datasets, calib_days=calib_days)
    mnf_thr_5 = pick_threshold_for_far(mnf_free, target_far=target_far)
    mnf_thr_1 = pick_threshold_for_far(mnf_free, target_far=0.01)

    comparison: List[Dict[str, object]] = []
    # Record MNF baseline on val
    mnf_rec_5 = float(np.mean(np.array(mnf_leak) > mnf_thr_5)) if mnf_leak else 0.0
    mnf_far_5 = float(np.mean(np.array(mnf_free) > mnf_thr_5)) if mnf_free else 0.0
    mnf_rec_1 = float(np.mean(np.array(mnf_leak) > mnf_thr_1)) if mnf_leak else 0.0

    best_variant = "floor_cusum"
    best_recall = -1.0
    thresholds_5: Dict[str, float] = {}
    thresholds_1: Dict[str, float] = {}

    for v in ALL_VARIANTS:
        thr5 = pick_threshold_for_far(v_free[v], target_far=target_far)
        thr1 = pick_threshold_for_far(v_free[v], target_far=0.01)
        thresholds_5[v] = thr5
        thresholds_1[v] = thr1
        rec5 = float(np.mean(np.array(v_leak[v]) > thr5)) if v_leak[v] else 0.0
        far5 = float(np.mean(np.array(v_free[v]) > thr5)) if v_free[v] else 0.0
        rec1 = float(np.mean(np.array(v_leak[v]) > thr1)) if v_leak[v] else 0.0
        comparison.append(
            {
                "variant": v,
                "label": VARIANT_LABELS[v],
                "thr_5pct_far": round(thr5, 4),
                "val_recall_at_5pct_far": round(rec5, 4),
                "val_far_at_5pct": round(far5, 4),
                "thr_1pct_far": round(thr1, 4),
                "val_recall_at_1pct_far": round(rec1, 4),
            }
        )
        # Prefer higher recall at 5% FAR (tie-break by 1% FAR recall)
        score_key = rec5 + 0.05 * rec1
        if score_key > best_recall:
            best_recall = score_key
            best_variant = v

    val_summary = {
        "n_val_leak": len(mnf_leak),
        "n_val_free": len(mnf_free),
        "target_far": target_far,
        "mnf_thr_5pct_far": round(mnf_thr_5, 4),
        "mnf_thr_1pct_far": round(mnf_thr_1, 4),
        "mnf_val_recall_at_5pct_far": round(mnf_rec_5, 4),
        "mnf_val_far_at_5pct": round(mnf_far_5, 4),
        "mnf_val_recall_at_1pct_far": round(mnf_rec_1, 4),
        "variants": comparison,
        "selected_variant": best_variant,
        "selected_label": VARIANT_LABELS[best_variant],
        "selected_thr_5pct_far": round(thresholds_5[best_variant], 4),
        "selected_thr_1pct_far": round(thresholds_1[best_variant], 4),
    }
    return best_variant, val_summary


def evaluate_on_test(
    test_datasets: list,
    variant: str,
    ts_thr_5: float,
    mnf_thr_5: float,
    ts_thr_1: float,
    mnf_thr_1: float,
    calib_days: int = CALIB_DAYS_DEFAULT,
    n1: float = N1_DEFAULT,
) -> Tuple[Dict[str, object], pd.DataFrame, pd.DataFrame]:
    """Apply frozen thresholds to the test split and collect per-scenario metrics."""
    rows: List[Dict[str, object]] = []
    inspection_records: List[Dict[str, object]] = []
    ts_leak_scores: List[float] = []
    ts_free_scores: List[float] = []
    mnf_leak_scores: List[float] = []
    mnf_free_scores: List[float] = []
    lit_night_vals: List[float] = []

    ts_1pct_tp = 0
    ts_1pct_fp = 0
    mnf_1pct_tp = 0
    mnf_1pct_fp = 0
    n_leak = 0
    n_free = 0

    for ds in test_datasets:
        meta = ds.metadata
        has_leak = bool(meta.get("has_leak", ds.has_leak))
        size_cls = str(meta.get("size_class", "none"))
        true_node = int(meta.get("leak_node", -1))
        leak_start = int(meta.get("leak_start_day", -1))
        true_loss = float(meta.get("true_extra_loss_l_per_day", 0.0))

        an = analyze_zone(
            ds,
            variant=variant,
            threshold=ts_thr_5,
            mnf_threshold=mnf_thr_5,
            calib_days=calib_days,
            n1=n1,
        )
        lit_night_vals.append(an.baseline.literal_night_mean_lps)
        ts_sc = an.variant_scores[variant]
        mnf_sc = an.baseline.max_stat

        if has_leak:
            n_leak += 1
            ts_leak_scores.append(ts_sc)
            mnf_leak_scores.append(mnf_sc)
            if ts_sc > ts_thr_1:
                ts_1pct_tp += 1
            if mnf_sc > mnf_thr_1:
                mnf_1pct_tp += 1
        else:
            n_free += 1
            ts_free_scores.append(ts_sc)
            mnf_free_scores.append(mnf_sc)
            if ts_sc > ts_thr_1:
                ts_1pct_fp += 1
            if mnf_sc > mnf_thr_1:
                mnf_1pct_fp += 1

        ts_alert_day = an.alert.alert_day if an.alert is not None else -1
        mnf_alert_day = an.baseline.alert.alert_day if an.baseline.alert is not None else -1

        ts_top1_ok = ts_top3_ok = 0
        ts_hop = 99
        mnf_top1_ok = mnf_top3_ok = 0
        mnf_hop = 99
        ts_top_ids = [t[0] for t in an.loc_detail.top_nodes]
        mnf_top_ids = [t[0] for t in an.baseline.top_nodes]

        if has_leak and true_node > 0:
            g = build_zone_graph(ds)
            if ts_top_ids:
                dists = [hop_distance(g, nid, true_node) for nid in ts_top_ids]
                ts_hop = dists[0]
                ts_top1_ok = int(dists[0] <= 1)
                ts_top3_ok = int(min(dists) <= 1)
            if mnf_top_ids:
                mdists = [hop_distance(g, nid, true_node) for nid in mnf_top_ids]
                mnf_hop = mdists[0]
                mnf_top1_ok = int(mdists[0] <= 1)
                mnf_top3_ok = int(min(mdists) <= 1)

        rows.append(
            {
                "zone_id": ds.zone_id,
                "seed": int(meta.get("seed", 0)),
                "has_leak": has_leak,
                "size_class": size_cls,
                "true_node": true_node,
                "leak_start_day": leak_start,
                "true_extra_loss_l_per_day": true_loss,
                "ts_max_score": round(ts_sc, 4),
                "ts_alert_day": ts_alert_day,
                "ts_loss_lpd": round(an.loss_l_per_day, 2),
                "ts_loss_low_lpd": round(an.loss_low_l_per_day, 2),
                "ts_loss_high_lpd": round(an.loss_high_l_per_day, 2),
                "ts_top1_node": ts_top_ids[0] if ts_top_ids else -1,
                "ts_top3_nodes": ",".join(str(x) for x in ts_top_ids),
                "ts_top1_conf": round(an.loc_detail.top_nodes[0][2], 4) if an.loc_detail.top_nodes else 0.0,
                "ts_top1_within1": ts_top1_ok,
                "ts_top3_within1": ts_top3_ok,
                "ts_hop_err": ts_hop,
                "mnf_max_score": round(mnf_sc, 4),
                "mnf_alert_day": mnf_alert_day,
                "mnf_loss_lpd": round(an.baseline.loss_l_per_day, 2),
                "mnf_top1_node": mnf_top_ids[0] if mnf_top_ids else -1,
                "mnf_top1_within1": mnf_top1_ok,
                "mnf_top3_within1": mnf_top3_ok,
                "mnf_hop_err": mnf_hop,
                "prv_savings_lpd": round(an.pressure_rec.estimated_daily_savings_l, 0),
                "explanation_headline": an.explanation.headline,
            }
        )

        if an.alert is not None:
            priority_node = ts_top_ids[0] if ts_top_ids else -1
            backups = ", ".join(f"N{x}" for x in ts_top_ids[1:]) if len(ts_top_ids) > 1 else "-"
            loss_val = an.loss_l_per_day
            if loss_val >= 25000:
                action = "Immediate acoustic survey & valve isolation"
            elif loss_val >= 10000:
                action = "Priority crew dispatch within 48 hours"
            else:
                action = "Schedule targeted step-test & sounding"
            inspection_records.append(
                {
                    "zone_id": ds.zone_id,
                    "priority_node": f"N{priority_node}" if priority_node > 0 else "-",
                    "backup_nodes": backups,
                    "confidence": round(an.loc_detail.top_nodes[0][2], 4) if an.loc_detail.top_nodes else 0.0,
                    "loss_l_per_day": round(loss_val, 0),
                    "loss_low_l_per_day": round(an.loss_low_l_per_day, 0),
                    "loss_high_l_per_day": round(an.loss_high_l_per_day, 0),
                    "alert_day": ts_alert_day,
                    "days_since_alert": max(40 - ts_alert_day, 0),
                    "prv_savings_lpd": round(an.pressure_rec.estimated_daily_savings_l, 0),
                    "recommended_action": action,
                    "true_size_class": size_cls,
                }
            )

    ts_metrics = aggregate_metrics(rows, prefix="ts", window_days=10)
    mnf_metrics = aggregate_metrics(rows, prefix="mnf", window_days=10)

    roc_ts = compute_roc_curve(ts_leak_scores, ts_free_scores)
    roc_mnf = compute_roc_curve(mnf_leak_scores, mnf_free_scores)

    # Also store showcase scenarios (clear win, both succeed, both miss) for honest demo/video
    per_sc_df = pd.DataFrame(rows)
    insp_df = (
        pd.DataFrame(inspection_records).sort_values("loss_l_per_day", ascending=False).reset_index(drop=True)
        if inspection_records
        else pd.DataFrame()
    )
    if len(insp_df):
        insp_df.insert(0, "rank", np.arange(1, len(insp_df) + 1))

    win_cands = per_sc_df[
        per_sc_df["has_leak"]
        & (per_sc_df["size_class"] == "medium")
        & (per_sc_df["ts_alert_day"] > 0)
        & (per_sc_df["mnf_alert_day"] < 0)
        & (per_sc_df["ts_top3_within1"] == 1)
    ]
    if win_cands.empty:
        win_cands = per_sc_df[
            per_sc_df["has_leak"]
            & (per_sc_df["ts_alert_day"] > 0)
            & (per_sc_df["mnf_alert_day"] < 0)
        ]
    both_ok = per_sc_df[
        per_sc_df["has_leak"] & (per_sc_df["ts_alert_day"] > 0) & (per_sc_df["mnf_alert_day"] > 0)
    ]
    both_miss = per_sc_df[
        per_sc_df["has_leak"] & (per_sc_df["ts_alert_day"] < 0) & (per_sc_df["mnf_alert_day"] < 0)
    ]

    summary = {
        "tanksense": ts_metrics,
        "mnf": mnf_metrics,
        "literal_02_04_mnf_mean_lps": round(float(np.mean(lit_night_vals)), 5),
        "at_1pct_far": {
            "ts_recall_any": round(ts_1pct_tp / max(n_leak, 1), 4),
            "ts_far": round(ts_1pct_fp / max(n_free, 1), 4),
            "mnf_recall_any": round(mnf_1pct_tp / max(n_leak, 1), 4),
            "mnf_far": round(mnf_1pct_fp / max(n_free, 1), 4),
        },
        "roc": {
            "tanksense": roc_ts,
            "mnf": roc_mnf,
        },
        "showcase_zones": {
            "tanksense_wins": str(win_cands.iloc[0]["zone_id"]) if len(win_cands) else str(per_sc_df.iloc[0]["zone_id"]),
            "both_detect": str(both_ok.iloc[0]["zone_id"]) if len(both_ok) else "",
            "both_miss": str(both_miss.iloc[0]["zone_id"]) if len(both_miss) else "",
        },
    }
    return summary, per_sc_df, insp_df


def run_full_evaluation(
    val_dir: Path = Path("data/sim/val"),
    test_dir: Path = Path("data/sim/test"),
    out_dir: Path = Path("src/tanksense/eval/results"),
    include_sensitivity: bool = True,
) -> Dict[str, object]:
    """Run validation selection, frozen test evaluation, sensitivity grid, and figures."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    print("Loading validation and test splits...")
    val_datasets = load_split(val_dir)
    test_datasets = load_split(test_dir)

    print("Step 1/4: Selecting best TankSense variant on validation split...")
    best_variant, val_summary = select_best_variant_on_val(val_datasets)
    ts_thr_5 = float(val_summary["selected_thr_5pct_far"])
    ts_thr_1 = float(val_summary["selected_thr_1pct_far"])
    mnf_thr_5 = float(val_summary["mnf_thr_5pct_far"])
    mnf_thr_1 = float(val_summary["mnf_thr_1pct_far"])

    print(f"  Selected: {best_variant} (val thr@5%FAR={ts_thr_5:.3f}, MNF thr@5%FAR={mnf_thr_5:.3f})")

    (out_dir / "variant_comparison.json").write_text(
        json.dumps(val_summary, indent=2), encoding="utf-8"
    )

    print("Step 2/4: Evaluating frozen thresholds on test split...")
    test_summary, per_sc_df, insp_df = evaluate_on_test(
        test_datasets=test_datasets,
        variant=best_variant,
        ts_thr_5=ts_thr_5,
        mnf_thr_5=mnf_thr_5,
        ts_thr_1=ts_thr_1,
        mnf_thr_1=mnf_thr_1,
    )

    per_sc_df.to_csv(out_dir / "per_scenario_test.csv", index=False)
    insp_df.to_csv(out_dir / "inspection_list.csv", index=False)

    sensitivity_data: Dict[str, object] = {}
    if include_sensitivity:
        print("Step 3/4: Running noise & missing-data sensitivity grid...")
        sensitivity_data = run_sensitivity_grid(
            variant=best_variant,
            ts_threshold=ts_thr_5,
            mnf_threshold=mnf_thr_5,
            noise_multipliers=[1.0, 2.0, 3.0],
            missing_fracs=[0.0, 0.10, 0.20],
            n_leak_per_cell=12,
            n_none_per_cell=12,
        )
        (out_dir / "sensitivity.json").write_text(
            json.dumps(sensitivity_data, indent=2), encoding="utf-8"
        )

    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "selected_variant": best_variant,
        "selected_label": VARIANT_LABELS[best_variant],
        "thresholds": {
            "ts_5pct_far": ts_thr_5,
            "ts_1pct_far": ts_thr_1,
            "mnf_5pct_far": mnf_thr_5,
            "mnf_1pct_far": mnf_thr_1,
        },
        "validation": val_summary,
        "tanksense": test_summary["tanksense"],
        "mnf": test_summary["mnf"],
        "literal_02_04_mnf_mean_lps": test_summary["literal_02_04_mnf_mean_lps"],
        "at_1pct_far": test_summary["at_1pct_far"],
        "roc": test_summary["roc"],
        "showcase_zones": test_summary["showcase_zones"],
        "sensitivity": sensitivity_data,
        "runtime_seconds": round(time.time() - t0, 2),
    }

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("Step 4/4: Generating figures...")
    showcase_id = str(test_summary["showcase_zones"]["tanksense_wins"])
    showcase_ds = next((d for d in test_datasets if d.zone_id == showcase_id), test_datasets[0])
    plot_three_day_realism(showcase_ds, fig_dir / "three_day_flow.png")
    plot_eval_comparison(results, fig_dir / "recall_comparison.png")
    plot_roc_curves(results, fig_dir / "roc_curve.png")

    ts_ov = results["tanksense"]["overall"]
    mnf_ov = results["mnf"]["overall"]
    print("\n=== TEST SPLIT SUMMARY (frozen thresholds from val <= 5% FAR) ===")
    print(f"Selected variant : {best_variant}")
    print(f"Literal 02-04 MNF: {results['literal_02_04_mnf_mean_lps']:.5f} L/s")
    print(f"TankSense Recall@10d: {(ts_ov['recall_10d'] or 0)*100:.1f}%  |  MNF: {(mnf_ov['recall_10d'] or 0)*100:.1f}%")
    print(f"TankSense Precision : {(ts_ov['precision'] or 0)*100:.1f}%  |  MNF: {(mnf_ov['precision'] or 0)*100:.1f}%")
    print(f"TankSense FAR       : {(ts_ov['far'] or 0)*100:.1f}%  |  MNF: {(mnf_ov['far'] or 0)*100:.1f}%")
    print(f"TankSense Top-3 (<=1 hop): {(ts_ov['top3_within1'] or 0)*100:.1f}%  |  MNF: {(mnf_ov['top3_within1'] or 0)*100:.1f}%")
    print(f"TankSense Loss MAPE : {ts_ov['loss_median_ape_pct']:.1f}%  |  MNF: {mnf_ov['loss_median_ape_pct']:.1f}%")
    print(f"Completed in {results['runtime_seconds']:.1f}s -> {out_dir / 'results.json'}")
    return results


def main() -> None:
    run_full_evaluation()


if __name__ == "__main__":
    main()
