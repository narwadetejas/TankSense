"""Publication-grade static Matplotlib figures (deck-ready, matching PRD palette)."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from tanksense.io.schema import ZoneDataset

NAVY = "#12172B"
TEAL = "#1E9FBF"
GREEN = "#1F8A3F"
GOLD = "#C9A227"
SLATE = "#64748B"
LIGHT_BG = "#F7F9FC"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=NAVY, labelsize=9.5)


def plot_three_day_realism(dataset: ZoneDataset, out_path: Path, start_day: int = 2) -> None:
    """Plot 3-day inlet flow proving zero night flow and shifting tank-filling tails."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fdf = dataset.flow.copy()
    fdf["timestamp"] = pd.to_datetime(fdf["timestamp"])
    dates = sorted(fdf["timestamp"].dt.strftime("%Y-%m-%d").unique())
    sel_dates = dates[start_day : start_day + 3]
    sub = fdf[fdf["timestamp"].dt.strftime("%Y-%m-%d").isin(sel_dates)]

    fig, ax = plt.subplots(figsize=(10, 4.1), dpi=160)
    fig.patch.set_facecolor(LIGHT_BG)
    _style_ax(ax)

    sch = dataset.schedule.copy()
    sch["window_start"] = pd.to_datetime(sch["window_start"])
    sch["window_end"] = pd.to_datetime(sch["window_end"])
    sch_sub = sch[sch["date"].astype(str).isin(sel_dates)]

    for i, row in enumerate(sch_sub.itertuples(index=False)):
        ax.axvspan(
            row.window_start,
            row.window_end,
            color=TEAL,
            alpha=0.10,
            label="Scheduled supply window" if i == 0 else None,
        )

    ax.plot(sub["timestamp"], sub["inlet_flow_lps"], color=NAVY, linewidth=1.6, label="Inlet flow (L/s)")
    ax.set_title(
        "Intermittent Supply Signature: Zero Night Flow & Shifting Tank-Filling Tails",
        fontsize=12.5,
        fontweight="bold",
        color=NAVY,
        pad=10,
    )
    ax.set_xlabel("Time (3 consecutive days)", color=NAVY, fontsize=10)
    ax.set_ylabel("Inlet Flow (L/s)", color=NAVY, fontsize=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_eval_comparison(results: Dict[str, object], out_path: Path) -> None:
    """Bar chart comparing TankSense vs MNF recall by leak size and overall."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts = results["tanksense"]  # type: ignore[index]
    mnf = results["mnf"]  # type: ignore[index]

    labels = ["Small\n(0.4 L/s)", "Medium\n(0.9 L/s)", "Large\n(1.8 L/s)", "Overall"]
    ts_rec = [
        (ts["by_size"]["small"]["recall_10d"] or 0.0) * 100.0,
        (ts["by_size"]["medium"]["recall_10d"] or 0.0) * 100.0,
        (ts["by_size"]["large"]["recall_10d"] or 0.0) * 100.0,
        (ts["overall"]["recall_10d"] or 0.0) * 100.0,
    ]
    mnf_rec = [
        (mnf["by_size"]["small"]["recall_10d"] or 0.0) * 100.0,
        (mnf["by_size"]["medium"]["recall_10d"] or 0.0) * 100.0,
        (mnf["by_size"]["large"]["recall_10d"] or 0.0) * 100.0,
        (mnf["overall"]["recall_10d"] or 0.0) * 100.0,
    ]

    x = np.arange(len(labels))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    fig.patch.set_facecolor(LIGHT_BG)
    _style_ax(ax)

    b1 = ax.bar(x - w / 2, mnf_rec, w, color=SLATE, label="MNF Baseline (<=5% FAR)")
    b2 = ax.bar(x + w / 2, ts_rec, w, color=TEAL, label="TankSense (<=5% FAR)")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.5, color=NAVY)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Detection Recall within 10 Days (%)", color=NAVY, fontsize=10)
    ax.set_title("TankSense vs Conventional MNF Baseline (Test Split)", fontsize=12.5, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_roc_curves(results: Dict[str, object], out_path: Path) -> None:
    """ROC-style recall vs false-alarm rate plot."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ts_roc = results["roc"]["tanksense"]  # type: ignore[index]
    mnf_roc = results["roc"]["mnf"]  # type: ignore[index]

    fig, ax = plt.subplots(figsize=(7.2, 4.4), dpi=160)
    fig.patch.set_facecolor(LIGHT_BG)
    _style_ax(ax)

    ax.plot(np.array(ts_roc["far"]) * 100, np.array(ts_roc["recall"]) * 100, color=TEAL, linewidth=2.2, label="TankSense")
    ax.plot(np.array(mnf_roc["far"]) * 100, np.array(mnf_roc["recall"]) * 100, color=SLATE, linewidth=2.0, linestyle="--", label="MNF Baseline")
    ax.axvline(5.0, color=GOLD, linestyle=":", linewidth=1.4, label="5% FAR operating point")
    ax.set_xlabel("False-Alarm Rate (%)", color=NAVY, fontsize=10)
    ax.set_ylabel("Detection Recall (%, any day post-leak)", color=NAVY, fontsize=10)
    ax.set_xlim(0, 40)
    ax.set_ylim(0, 102)
    ax.set_title("Recall vs False-Alarm Rate (Test Split)", fontsize=12, fontweight="bold", color=NAVY, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
