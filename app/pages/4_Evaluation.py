"""Page 4: Evaluation, head-to-head TankSense vs MNF metrics, ROC, sensitivity sliders, honesty."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import (
    GOLD,
    NAVY,
    NAVY_SOFT,
    SLATE,
    TEAL,
    TEAL_DARK,
    inject_theme,
    kpi_card,
    load_results,
    render_page_header,
    render_sidebar_summary,
    render_status_bar,
    style_plotly,
)

st.set_page_config(page_title="Evaluation · TankSense", page_icon="💧", layout="wide")
inject_theme()
results = load_results()
render_sidebar_summary(results)
render_status_bar("PAGE 4 · BENCHMARK EVALUATION (FROZEN TEST SPLIT)")

render_page_header(
    eyebrow="Empirical Benchmark",
    title="TankSense vs Conventional MNF",
    subtitle=(
        "All numbers below are generated directly from a held-out test split (100 leak + 100 leak-free zones) "
        "using thresholds frozen on a separate validation split at ≤ 5% false-alarm rate."
    ),
)

if results is None:
    st.error("Evaluation results missing. Run `python scripts/run_all.py`.")
    st.stop()

ts = results["tanksense"]
mnf = results["mnf"]
ts_ov = ts["overall"]
mnf_ov = mnf["overall"]


def _fmt_pct(val):
    return f"{val * 100.0:.1f}%" if val is not None else "-"


def _fmt_num(val, suffix=""):
    return f"{val:.2f}{suffix}" if val is not None else "-"


# Top KPI summary
k1, k2, k3, k4 = st.columns(4, gap="medium")
d_rec = ((ts_ov["recall_10d"] or 0) - (mnf_ov["recall_10d"] or 0)) * 100.0
with k1:
    st.markdown(
        kpi_card(
            "Overall Recall (10d)",
            _fmt_pct(ts_ov["recall_10d"]),
            f"{d_rec:+.1f} pts vs MNF ({_fmt_pct(mnf_ov['recall_10d'])})",
            accent="teal",
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        kpi_card(
            "Precision / FAR",
            _fmt_pct(ts_ov["precision"]),
            f"FAR {_fmt_pct(ts_ov['far'])} (MNF FAR {_fmt_pct(mnf_ov['far'])})",
            accent="green",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        kpi_card(
            "Top-3 Localisation (&le;1 hop)",
            _fmt_pct(ts_ov["top3_within1"]),
            f"vs MNF naive {_fmt_pct(mnf_ov['top3_within1'])}",
            accent="teal",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        kpi_card(
            "Loss Error (Median APE)",
            _fmt_num(ts_ov["loss_median_ape_pct"], "%"),
            f"vs MNF {_fmt_num(mnf_ov['loss_median_ape_pct'], '%')}",
            accent="gold",
        ),
        unsafe_allow_html=True,
    )

# Side-by-side charts: Recall by leak size + ROC curve
c1, c2 = st.columns([1.05, 1.0], gap="medium")
with c1:
    labels = ["Small (0.4 L/s)", "Medium (0.9 L/s)", "Large (1.8 L/s)", "Overall"]
    ts_vals = [
        (ts["by_size"]["small"]["recall_10d"] or 0) * 100,
        (ts["by_size"]["medium"]["recall_10d"] or 0) * 100,
        (ts["by_size"]["large"]["recall_10d"] or 0) * 100,
        (ts_ov["recall_10d"] or 0) * 100,
    ]
    mnf_vals = [
        (mnf["by_size"]["small"]["recall_10d"] or 0) * 100,
        (mnf["by_size"]["medium"]["recall_10d"] or 0) * 100,
        (mnf["by_size"]["large"]["recall_10d"] or 0) * 100,
        (mnf_ov["recall_10d"] or 0) * 100,
    ]
    fig_rec = go.Figure()
    fig_rec.add_trace(
        go.Bar(
            name="MNF Baseline (≤5% FAR)",
            x=labels,
            y=mnf_vals,
            marker_color=SLATE,
            text=[f"{v:.1f}%" for v in mnf_vals],
            textposition="outside",
            textfont=dict(size=10.5, color=SLATE),
        )
    )
    fig_rec.add_trace(
        go.Bar(
            name="TankSense (≤5% FAR)",
            x=labels,
            y=ts_vals,
            marker_color=TEAL,
            text=[f"{v:.1f}%" for v in ts_vals],
            textposition="outside",
            textfont=dict(size=10.5, color=TEAL_DARK),
        )
    )
    fig_rec.update_layout(
        barmode="group",
        title="Detection Recall within 10 Days by Leak Size",
        yaxis_title="Recall (%)",
        yaxis_range=[0, 114],
    )
    style_plotly(fig_rec, height=360, margin={"l": 56, "r": 24, "t": 78, "b": 48})
    with st.container(border=True):
        st.plotly_chart(fig_rec, width="stretch")

with c2:
    ts_roc = results["roc"]["tanksense"]
    mnf_roc = results["roc"]["mnf"]
    fig_roc = go.Figure()
    fig_roc.add_trace(
        go.Scatter(
            x=np.array(ts_roc["far"]) * 100,
            y=np.array(ts_roc["recall"]) * 100,
            mode="lines",
            name="TankSense",
            line=dict(color=TEAL, width=2.5),
            hovertemplate="FAR: %{x:.1f}%<br>Recall: %{y:.1f}%<extra></extra>",
        )
    )
    fig_roc.add_trace(
        go.Scatter(
            x=np.array(mnf_roc["far"]) * 100,
            y=np.array(mnf_roc["recall"]) * 100,
            mode="lines",
            name="MNF Baseline",
            line=dict(color=SLATE, width=2.1, dash="dash"),
            hovertemplate="FAR: %{x:.1f}%<br>Recall: %{y:.1f}%<extra></extra>",
        )
    )
    fig_roc.add_vline(
        x=5.0,
        line_dash="dot",
        line_color=GOLD,
        line_width=1.6,
        annotation_text="5% FAR budget",
        annotation_position="top right",
        annotation_font=dict(size=11, color="#8D6E0A"),
    )
    fig_roc.update_layout(
        title="Recall vs False-Alarm Rate (Test Split)",
        xaxis_title="False-Alarm Rate (%)",
        yaxis_title="Detection Recall (%, any day post-leak)",
        xaxis_range=[0, 35],
        yaxis_range=[0, 104],
    )
    style_plotly(fig_roc, height=345)
    with st.container(border=True):
        st.plotly_chart(fig_roc, width="stretch")

# Detailed metrics table (overall + by size)
st.markdown('<div class="ts-section-head">Complete Head-to-Head Metrics Table</div>', unsafe_allow_html=True)
tbl_rows = []
for key_name, ts_m, mnf_m in [
    ("Overall (n=100 leak / 100 free)", ts_ov, mnf_ov),
    ("Small (0.4 L/s)", ts["by_size"]["small"], mnf["by_size"]["small"]),
    ("Medium (0.9 L/s)", ts["by_size"]["medium"], mnf["by_size"]["medium"]),
    ("Large (1.8 L/s)", ts["by_size"]["large"], mnf["by_size"]["large"]),
]:
    tbl_rows.append(
        {
            "Slice": key_name,
            "TS Recall (10d)": _fmt_pct(ts_m["recall_10d"]),
            "MNF Recall (10d)": _fmt_pct(mnf_m["recall_10d"]),
            "TS Precision": _fmt_pct(ts_m["precision"]),
            "MNF Precision": _fmt_pct(mnf_m["precision"]),
            "TS Delay (d)": _fmt_num(ts_m["median_delay_days"]),
            "MNF Delay (d)": _fmt_num(mnf_m["median_delay_days"]),
            "TS Top-1": _fmt_pct(ts_m["top1_within1"]),
            "TS Top-3": _fmt_pct(ts_m["top3_within1"]),
            "MNF Top-3": _fmt_pct(mnf_m["top3_within1"]),
            "TS Hops": _fmt_num(ts_m["mean_hop_error"]),
            "TS Loss APE": _fmt_num(ts_m["loss_median_ape_pct"], "%"),
            "MNF Loss APE": _fmt_num(mnf_m["loss_median_ape_pct"], "%"),
        }
    )
st.dataframe(pd.DataFrame(tbl_rows), width="stretch", hide_index=True)

far1 = results.get("at_1pct_far", {})
st.caption(
    f"Strict 1% FAR operating check, TankSense recall (any day post-leak): "
    f"{_fmt_pct(far1.get('ts_recall_any'))} at {_fmt_pct(far1.get('ts_far'))} FAR vs "
    f"MNF {_fmt_pct(far1.get('mnf_recall_any'))} at {_fmt_pct(far1.get('mnf_far'))} FAR. "
    f"Literal 02:00–04:00 night flow averages {results.get('literal_02_04_mnf_mean_lps', 0):.5f} L/s."
)

# Sensitivity analysis interactive explorer
sens = results.get("sensitivity", {})
sens_rows = sens.get("rows", [])
if sens_rows:
    st.markdown('<div class="ts-section-head">Sensitivity Analysis: Sensor Noise & Missing Data</div>', unsafe_allow_html=True)
    sc_df = pd.DataFrame(sens_rows)

    sl1, sl2, s_kpi = st.columns([1.0, 1.0, 1.6], gap="medium")
    with sl1:
        sel_noise = st.select_slider("Sensor noise multiplier", options=sens["noise_multipliers"], value=1.0, format_func=lambda x: f"{x:.0f}×")
    with sl2:
        sel_miss = st.select_slider("Missing-data fraction", options=sens["missing_fracs"], value=0.0, format_func=lambda x: f"{int(x * 100)}%")

    match = sc_df[(sc_df["noise_multiplier"] == sel_noise) & (sc_df["missing_frac"] == sel_miss)]
    if len(match):
        r0 = match.iloc[0]
        with s_kpi:
            st.markdown(
                f"""
                <div class="ts-card-tight" style="display:flex;justify-content:space-between;align-items:center;margin-top:0.2rem;">
                  <div>
                    <div class="ts-kpi-label" style="margin-bottom:0.1rem;">TankSense Recall @ {sel_noise:.0f}× / {int(sel_miss*100)}% miss</div>
                    <div style="font-size:1.35rem;font-weight:700;color:{TEAL_DARK};font-variant-numeric:tabular-nums;">{r0['ts_recall_10d']*100:.1f}% <span style="font-size:0.85rem;font-weight:500;color:{SLATE};">vs {r0['mnf_recall_10d']*100:.1f}% MNF</span></div>
                  </div>
                  <div style="text-align:right;">
                    <div class="ts-kpi-label" style="margin-bottom:0.1rem;">Loss MAPE</div>
                    <div style="font-size:1.2rem;font-weight:700;color:{NAVY};font-variant-numeric:tabular-nums;">{r0['ts_loss_mape_pct'] if pd.notna(r0['ts_loss_mape_pct']) else '-'}%</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    sub_noise = sc_df[sc_df["missing_frac"] == sel_miss].sort_values("noise_multiplier")
    fig_s = go.Figure()
    fig_s.add_trace(
        go.Scatter(
            x=sub_noise["noise_multiplier"],
            y=sub_noise["ts_recall_10d"] * 100,
            mode="lines+markers",
            name="TankSense Recall (%)",
            line=dict(color=TEAL, width=2.4),
            marker=dict(size=8, color=TEAL_DARK),
        )
    )
    fig_s.add_trace(
        go.Scatter(
            x=sub_noise["noise_multiplier"],
            y=sub_noise["mnf_recall_10d"] * 100,
            mode="lines+markers",
            name="MNF Recall (%)",
            line=dict(color=SLATE, width=2.0, dash="dash"),
            marker=dict(size=7, color=SLATE),
        )
    )
    fig_s.update_layout(
        title=f"Recall Robustness vs Sensor Noise (Missing Data = {int(sel_miss*100)}%)",
        xaxis_title="Sensor Noise Multiplier (×)",
        yaxis_title="Recall within 10 Days (%)",
        xaxis=dict(tickvals=sens["noise_multipliers"], ticktext=[f"{x:.0f}×" for x in sens["noise_multipliers"]]),
        yaxis_range=[0, 108],
    )
    style_plotly(fig_s, height=295)
    with st.container(border=True):
        st.plotly_chart(fig_s, width="stretch")

# Validation Variant Selection Audit
val = results.get("validation", {})
if val.get("variants"):
    st.markdown('<div class="ts-section-head">Validation Split: Detector Variant Selection Audit</div>', unsafe_allow_html=True)
    vdf = pd.DataFrame(val["variants"])
    vdf["Selected"] = vdf["variant"].apply(lambda v: "SELECTED" if v == val["selected_variant"] else "")
    vdf["Val Recall @5% FAR"] = (vdf["val_recall_at_5pct_far"] * 100).round(1).astype(str) + "%"
    vdf["Val Recall @1% FAR"] = (vdf["val_recall_at_1pct_far"] * 100).round(1).astype(str) + "%"
    vdf = vdf.rename(columns={"label": "Method Variant", "thr_5pct_far": "Frozen Thr (5% FAR)"})
    st.dataframe(
        vdf[["Method Variant", "Frozen Thr (5% FAR)", "Val Recall @5% FAR", "Val Recall @1% FAR", "Selected"]],
        width="stretch",
        hide_index=True,
    )

# Honest note card
st.markdown(
    f"""
    <div class="ts-card" style="border-left:3px solid {GOLD};margin-top:0.8rem;">
      <div class="ts-card-title" style="color:#8D6E0A;">Transparency &amp; Limitations</div>
      <div style="font-size:0.86rem;color:{NAVY_SOFT};line-height:1.58;">
        Results above are measured on synthetic scenarios generated by TankSense's physics simulator
        (25-node random tree, pressure-dependent tank filling, FAVAD leakage law, jittered schedules).
        No real municipal SCADA data or live infrastructure control is used. When organiser-provided
        data is released, run <code>io/adapter_organiser.py</code> and re-execute <code>make eval</code>
        to compare synthetic and organiser benchmarks side by side.
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)
