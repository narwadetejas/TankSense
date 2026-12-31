"""Page 1: Zone Overview, flow profile, TankSense leak index, and MNF baseline side by side."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tanksense.core.pipeline import analyze_zone
from tanksense.io.loader import load_single_zone_from_split, load_split_index
from theme import (
    GOLD,
    GREEN,
    IS_CLOUD_DEMO,
    NAVY,
    SLATE,
    TEAL,
    TEAL_DARK,
    TEST_SPLIT_DIR,
    inject_theme,
    kpi_card,
    load_results,
    render_page_header,
    render_sidebar_summary,
    render_status_bar,
    style_plotly,
)

st.set_page_config(page_title="Overview · TankSense", page_icon="💧", layout="wide")
inject_theme()
results = load_results()
render_sidebar_summary(results)
render_status_bar("PAGE 1 · ZONE OVERVIEW")

render_page_header(
    eyebrow="Zone Monitoring",
    title="Zone Overview & Detection Comparison",
    subtitle=(
        "Inspect a zone's intermittent inlet flow alongside TankSense and the frozen "
        "conventional MNF baseline under the exact same false-alarm threshold (≤ 5% FAR)."
    ),
)

if results is None or not TEST_SPLIT_DIR.exists():
    st.error("Simulated test dataset or results missing. Run `python scripts/run_all.py`.")
    st.stop()

manifest = load_split_index(TEST_SPLIT_DIR)
showcase = results.get("showcase_zones", {})
selected_variant = results["selected_variant"]
ts_thr = float(results["thresholds"]["ts_5pct_far"])
mnf_thr = float(results["thresholds"]["mnf_5pct_far"])


@st.cache_data(ttl=300, show_spinner=False)
def _load_and_analyze(zone_id: str, variant: str, t_thr: float, m_thr: float):
    ds = load_single_zone_from_split(TEST_SPLIT_DIR, zone_id)
    an = analyze_zone(ds, variant=variant, threshold=t_thr, mnf_threshold=m_thr)
    return ds, an


if IS_CLOUD_DEMO:
    st.caption(
        "Cloud demo bundle active (8 representative zones covering showcase win, both-detect, both-miss, "
        "small/medium/large leaks, and leak-free controls). Run `python scripts/run_all.py` locally for all 200 zones."
    )

# Filter bar inside a calm card
fc1, fc2, fc3, fc4 = st.columns([1.15, 1.35, 1.15, 0.9], gap="medium")
with fc1:
    filter_mode = st.selectbox(
        "Scenario filter",
        ["Showcase (curated)", "All test zones", "Leak: medium", "Leak: large", "Leak: small", "Leak-free"],
        index=0,
    )

if filter_mode == "Showcase (curated)":
    opts = []
    label_map = {}
    for key, desc in [
        ("tanksense_wins", "TankSense detects · MNF misses"),
        ("both_detect", "Both detect (large/clear leak)"),
        ("both_miss", "Both miss (honest limit case)"),
    ]:
        zid = showcase.get(key, "")
        if zid and zid in manifest["zone_id"].values:
            opts.append(zid)
            label_map[zid] = f"{zid}, {desc}"
    if not opts:
        opts = manifest["zone_id"].head(5).tolist()
        label_map = {z: z for z in opts}
else:
    if filter_mode == "All test zones":
        sub_m = manifest
    elif filter_mode == "Leak-free":
        sub_m = manifest[manifest["size_class"] == "none"]
    else:
        sz = filter_mode.split(": ")[1]
        sub_m = manifest[manifest["size_class"] == sz]
    opts = sub_m["zone_id"].tolist()
    label_map = {
        r["zone_id"]: f"{r['zone_id']} · {r['size_class']} (seed {r['seed']})"
        for _, r in sub_m.iterrows()
    }

with fc2:
    zone_id = st.selectbox("Select zone", opts, format_func=lambda z: label_map.get(z, z))
with fc3:
    day_range = st.slider("Flow chart day span", min_value=1, max_value=40, value=(15, 20))
with fc4:
    show_night = st.toggle("Show 02–04h night flow", value=False)

ds, an = _load_and_analyze(zone_id, selected_variant, ts_thr, mnf_thr)
meta = ds.metadata
has_leak = bool(meta.get("has_leak", ds.has_leak))
leak_start = int(meta.get("leak_start_day", -1))

# KPI Row
ts_det = an.alert is not None
mnf_det = an.baseline.alert is not None
k1, k2, k3, k4 = st.columns(4, gap="medium")
with k1:
    st.markdown(
        kpi_card(
            "TankSense Status",
            "LEAK DETECTED" if ts_det else "NO ALERT",
            f"Alert day {an.alert.alert_day} · {selected_variant.replace('_cusum', '')}"
            if ts_det
            else f"Peak stat {an.variant_scores[selected_variant]:.2f} &le; thr {ts_thr:.2f}",
            accent="green" if (ts_det and has_leak) else ("crimson" if ts_det else "slate"),
        ),
        unsafe_allow_html=True,
    )
with k2:
    st.markdown(
        kpi_card(
            "Estimated Water Loss",
            f"{an.loss_l_per_day:,.0f} L/d" if ts_det else "-",
            f"90% CI: {an.loss_low_l_per_day:,.0f}–{an.loss_high_l_per_day:,.0f} L/day"
            if ts_det
            else "No excess leak loss triggered",
            accent="teal",
        ),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        kpi_card(
            "Conventional MNF",
            f"DAY {an.baseline.alert.alert_day}" if mnf_det else "MISSED",
            f"Peak z={an.baseline.max_stat:.2f} vs thr {mnf_thr:.2f} · 02–04h: {an.baseline.literal_night_mean_lps:.2f} L/s",
            accent="gold" if mnf_det else "slate",
        ),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        kpi_card(
            "Ground Truth (Reference)",
            f"{str(meta.get('size_class', 'none')).upper()} LEAK" if has_leak else "LEAK-FREE",
            f"Starts day {leak_start} · true loss {float(meta.get('true_extra_loss_l_per_day', 0)):,.0f} L/d"
            if has_leak
            else f"Zero injected leak · seed {meta.get('seed', '-')}",
            accent="teal" if has_leak else "green",
        ),
        unsafe_allow_html=True,
    )

# Full-width Inlet Flow chart with shaded supply windows
fdf = ds.flow.copy()
fdf["timestamp"] = pd.to_datetime(fdf["timestamp"])
base_date = fdf["timestamp"].min().normalize()
t_start = base_date + pd.Timedelta(days=day_range[0] - 1)
t_end = base_date + pd.Timedelta(days=day_range[1])
f_sub = fdf[(fdf["timestamp"] >= t_start) & (fdf["timestamp"] < t_end)]

sch = ds.schedule.copy()
sch["window_start"] = pd.to_datetime(sch["window_start"])
sch["window_end"] = pd.to_datetime(sch["window_end"])
sch_sub = sch[(sch["window_start"] >= t_start) & (sch["window_start"] < t_end)]

fig_flow = go.Figure()
for row in sch_sub.itertuples(index=False):
    fig_flow.add_vrect(
        x0=row.window_start,
        x1=row.window_end,
        fillcolor=TEAL,
        opacity=0.09,
        line_width=0,
        layer="below",
    )

fig_flow.add_trace(
    go.Scatter(
        x=f_sub["timestamp"],
        y=f_sub["inlet_flow_lps"],
        mode="lines",
        name="Inlet flow (L/s)",
        line=dict(color=NAVY, width=1.8),
        hovertemplate="%{x|%b %d %H:%M}<br>Flow: %{y:.2f} L/s<extra></extra>",
    )
)

if show_night:
    night_sub = f_sub[(f_sub["timestamp"].dt.hour >= 2) & (f_sub["timestamp"].dt.hour < 4)]
    fig_flow.add_trace(
        go.Scatter(
            x=night_sub["timestamp"],
            y=night_sub["inlet_flow_lps"],
            mode="markers",
            name="Literal 02:00–04:00 MNF window",
            marker=dict(color=GOLD, size=5),
        )
    )

if has_leak and leak_start >= day_range[0] and leak_start <= day_range[1]:
    leak_ts = base_date + pd.Timedelta(days=leak_start - 1)
    fig_flow.add_vline(x=leak_ts, line_width=1.4, line_dash="dash", line_color="#B83232")
    fig_flow.add_annotation(
        x=leak_ts,
        y=1.02,
        yref="paper",
        text=f"Leak starts (Day {leak_start})",
        showarrow=False,
        font=dict(size=11, color="#B83232"),
        xanchor="left",
    )

fig_flow.update_layout(
    title=f"Inlet Flow Profile, {zone_id} (Days {day_range[0]}–{day_range[1]}, shaded = scheduled supply windows)",
    xaxis_title="Timestamp",
    yaxis_title="Inlet Flow (L/s)",
)
style_plotly(fig_flow, height=340)
with st.container(border=True):
    st.plotly_chart(fig_flow, width="stretch")

# Side-by-side TankSense vs MNF daily detection curves
left, right = st.columns(2, gap="medium")

days_x = an.daily_df["day_index"].to_numpy()
with left:
    fig_ts = go.Figure()
    fig_ts.add_vrect(x0=1, x1=15, fillcolor="#94A3B8", opacity=0.09, line_width=0, layer="below")
    fig_ts.add_trace(
        go.Scatter(
            x=days_x,
            y=an.chosen_stat_series,
            mode="lines+markers",
            name="TankSense statistic",
            line=dict(color=TEAL, width=2.2),
            marker=dict(size=4.5, color=TEAL_DARK),
            hovertemplate="Day %{x}<br>Statistic: %{y:.2f}<extra></extra>",
        )
    )
    fig_ts.add_hline(
        y=ts_thr,
        line_dash="dash",
        line_color=GOLD,
        line_width=1.6,
        annotation_text=f"5% FAR thr ({ts_thr:.2f})",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#8D6E0A"),
    )
    if has_leak:
        fig_ts.add_vline(x=leak_start, line_dash="dot", line_color="#B83232", line_width=1.3)
    if an.alert is not None:
        fig_ts.add_vline(x=an.alert.alert_day, line_dash="solid", line_color=GREEN, line_width=1.7)
        fig_ts.add_annotation(
            x=an.alert.alert_day,
            y=0.95,
            yref="paper",
            text=f"Alert Day {an.alert.alert_day} ",
            showarrow=False,
            font=dict(size=11, color=GREEN),
            xanchor="right",
        )
    fig_ts.update_layout(
        title="TankSense Detector Statistic (CUSUM)",
        xaxis_title="Day",
        yaxis_title="CUSUM Statistic (std units)",
    )
    style_plotly(fig_ts, height=315)
    with st.container(border=True):
        st.plotly_chart(fig_ts, width="stretch")

with right:
    mnf_df = an.baseline.daily_mnf
    fig_mnf = go.Figure()
    fig_mnf.add_vrect(x0=1, x1=15, fillcolor="#94A3B8", opacity=0.09, line_width=0, layer="below")
    fig_mnf.add_trace(
        go.Scatter(
            x=mnf_df["day_index"],
            y=mnf_df["z_score"],
            mode="lines+markers",
            name="MNF 3-day z-score",
            line=dict(color=SLATE, width=2.0),
            marker=dict(size=4.5, color=SLATE),
            hovertemplate="Day %{x}<br>z-score: %{y:.2f}<extra></extra>",
        )
    )
    fig_mnf.add_hline(
        y=mnf_thr,
        line_dash="dash",
        line_color=GOLD,
        line_width=1.6,
        annotation_text=f"5% FAR thr ({mnf_thr:.2f})",
        annotation_position="top left",
        annotation_font=dict(size=11, color="#8D6E0A"),
    )
    if has_leak:
        fig_mnf.add_vline(x=leak_start, line_dash="dot", line_color="#B83232", line_width=1.3)
    if an.baseline.alert is not None:
        fig_mnf.add_vline(x=an.baseline.alert.alert_day, line_dash="solid", line_color=GOLD, line_width=1.7)
        fig_mnf.add_annotation(
            x=an.baseline.alert.alert_day,
            y=0.95,
            yref="paper",
            text=f" Alert Day {an.baseline.alert.alert_day}",
            showarrow=False,
            font=dict(size=11, color="#8D6E0A"),
            xanchor="left",
        )
    fig_mnf.update_layout(
        title="Conventional MNF Baseline (3-Day Rolling z-Score)",
        xaxis_title="Day",
        yaxis_title="MNF z-score (std units)",
    )
    style_plotly(fig_mnf, height=315)
    with st.container(border=True):
        st.plotly_chart(fig_mnf, width="stretch")

# Compact bottom row: pressure-normalised C_hat daily trend
fig_c = go.Figure()
fig_c.add_vrect(x0=1, x1=15, fillcolor="#94A3B8", opacity=0.09, line_width=0, layer="below")
fig_c.add_trace(
    go.Scatter(
        x=an.daily_df["day_index"],
        y=an.daily_df["c_hat"],
        mode="lines+markers",
        name="Daily Leak Index C_hat",
        line=dict(color=NAVY, width=2.0),
        marker=dict(size=5, color=TEAL),
        hovertemplate="Day %{x}<br>C_hat: %{y:.4f} L/(s·m^1.18)<extra></extra>",
    )
)
fig_c.add_trace(
    go.Scatter(
        x=an.daily_df["day_index"],
        y=an.daily_df["q_floor_mean"] / 100.0,
        visible="legendonly",
        name="Scaled Q_floor (ref)",
    )
)
if has_leak:
    fig_c.add_vline(x=leak_start, line_dash="dot", line_color="#B83232", line_width=1.3)
fig_c.update_layout(
    title="Daily Pressure-Normalised Leak Index C_hat = Q_floor / P_floor^1.18",
    xaxis_title="Day (days 1–15 shaded = leak-free calibration)",
    yaxis_title="Leak Index C_hat (L / (s · m^1.18))",
)
style_plotly(fig_c, height=265)
with st.container(border=True):
    st.plotly_chart(fig_c, width="stretch")
