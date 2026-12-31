"""Noise and missing-data sensitivity analysis (PRD Section 9.4)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from tanksense import CALIB_DAYS_DEFAULT
from tanksense.core.pipeline import analyze_zone
from tanksense.sim.scenarios import SimConfig, simulate_zone


def run_sensitivity_grid(
    variant: str,
    ts_threshold: float,
    mnf_threshold: float,
    noise_multipliers: List[float] | None = None,
    missing_fracs: List[float] | None = None,
    n_leak_per_cell: int = 30,
    n_none_per_cell: int = 30,
    base_seed: int = 777,
    calib_days: int = CALIB_DAYS_DEFAULT,
) -> Dict[str, object]:
    """Evaluate TankSense vs MNF across noise multipliers and missing-data fractions."""
    noises = noise_multipliers or [1.0, 2.0, 3.0]
    missings = missing_fracs or [0.0, 0.10, 0.20]
    sizes = ["small", "medium", "large"]

    grid_rows: List[Dict[str, object]] = []
    for nm in noises:
        for mf in missings:
            cfg = SimConfig(noise_multiplier=nm, missing_frac=mf)
            ts_tp = 0
            mnf_tp = 0
            ts_fp = 0
            mnf_fp = 0
            ts_apes: List[float] = []
            mnf_apes: List[float] = []

            for i in range(n_none_per_cell):
                sim = simulate_zone(f"SN_N_{i}", seed=base_seed * 100 + i, size_class="none", config=cfg)
                an = analyze_zone(
                    sim.dataset,
                    variant=variant,
                    threshold=ts_threshold,
                    mnf_threshold=mnf_threshold,
                    calib_days=calib_days,
                )
                if an.alert is not None:
                    ts_fp += 1
                if an.baseline.alert is not None:
                    mnf_fp += 1

            for i in range(n_leak_per_cell):
                sz = sizes[i % len(sizes)]
                sim = simulate_zone(
                    f"SN_{sz[0].upper()}_{i}", seed=base_seed * 100 + 50 + i, size_class=sz, config=cfg
                )
                an = analyze_zone(
                    sim.dataset,
                    variant=variant,
                    threshold=ts_threshold,
                    mnf_threshold=mnf_threshold,
                    calib_days=calib_days,
                )
                leak_start = int(sim.dataset.metadata["leak_start_day"])
                true_loss = sim.true_extra_loss_l_per_day
                if an.alert is not None and an.alert.alert_day >= leak_start:
                    if an.alert.alert_day - leak_start <= 10:
                        ts_tp += 1
                    if true_loss > 0:
                        ts_apes.append(abs(an.loss_l_per_day - true_loss) / true_loss * 100.0)
                if an.baseline.alert is not None and an.baseline.alert.alert_day >= leak_start:
                    if an.baseline.alert.alert_day - leak_start <= 10:
                        mnf_tp += 1
                    if true_loss > 0:
                        mnf_apes.append(abs(an.baseline.loss_l_per_day - true_loss) / true_loss * 100.0)

            grid_rows.append(
                {
                    "noise_multiplier": float(nm),
                    "missing_frac": float(mf),
                    "ts_recall_10d": round(ts_tp / max(n_leak_per_cell, 1), 4),
                    "ts_far": round(ts_fp / max(n_none_per_cell, 1), 4),
                    "ts_loss_mape_pct": round(float(np.median(ts_apes)), 2) if ts_apes else None,
                    "mnf_recall_10d": round(mnf_tp / max(n_leak_per_cell, 1), 4),
                    "mnf_far": round(mnf_fp / max(n_none_per_cell, 1), 4),
                    "mnf_loss_mape_pct": round(float(np.median(mnf_apes)), 2) if mnf_apes else None,
                }
            )

    return {
        "noise_multipliers": noises,
        "missing_fracs": missings,
        "n_leak_per_cell": n_leak_per_cell,
        "n_none_per_cell": n_none_per_cell,
        "rows": grid_rows,
    }
