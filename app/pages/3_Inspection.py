"""Page 3: Ranked Inspection List, loss-prioritised crew dispatch with CSV download."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from theme import (
    CRIMSON,
    GOLD,
    INSPECTION_CSV,
    SLATE,
    TEAL,
    inject_theme,
    kpi_card,
    load_results,
    render_page_header,
    render_sidebar_summary,
    render_status_bar,
    style_plotly,
)

st.set_page_config(page_title="Inspection List · TankSense", page_icon="💧", layout="wide")
inject_theme()
results = load_results()
render_sidebar_summary(results)
render_status_bar("PAGE 3 · RANKED INSPECTION LIST")

render_page_header(
    eyebrow="Maintenance Dispatch",
    title="Loss-Ranked Inspection List",
    subtitle=(
        "Every flagged zone ranked by estimated excess litres lost per day (with 90% bootstrap CI), "
        "so utility crews investigate the highest-impact leaks first."
    ),
)

if not INSPECTION_CSV.exists():
    st.error("Inspection list not found. Run `python scripts/run_all.py` first.")
    st.stop()

df = pd.read_csv(INSPECTION_CSV)
if df.empty:
    st.info("No zones triggered an alert at the current operating threshold.")
    st.stop()

# Filters
f1, f2, f3, f4 = st.columns([1.2, 1.3, 1.2, 0.9], gap="medium")
with f1:
    search_q = st.text_input("Search zone ID", placeholder="e.g. TEST_L")
with f2:
    actions = ["All tiers"] + sorted(df["recommended_action"].unique().tolist())
    sel_action = st.selectbox("Action tier", actions)
with f3:
    max_loss = int(df["loss_l_per_day"].max())
    min_loss = st.slider("Min loss (L/day)", 0, max(max_loss, 1000), 0, step=1000)
with f4:
    st.markdown("<div style='height:1.72rem'></div>", unsafe_allow_html=True)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export CSV",
        data=csv_bytes,
        file_name="tanksense_inspection_list.csv",
        mime="text/csv",
        width="stretch",
    )

view = df.copy()
if search_q.strip():
    view = view[view["zone_id"].str.contains(search_q.strip(), case=False, na=False)]
if sel_action != "All tiers":
    view = view[view["recommended_action"] == sel_action]
view = view[view["loss_l_per_day"] >= min_loss].reset_index(drop=True)

# Summary KPIs
k1, k2, k3, k4 = st.columns(4, gap="medium")
total_loss = float(view["loss_l_per_day"].sum())
total_prv = float(view["prv_savings_lpd"].sum()) if "prv_savings_lpd" in view.columns else 0.0
imm_count = int((view["loss_l_per_day"] >= 25000).sum())
with k1:
    st.markdown(kpi_card("Flagged Zones", f"{len(view)}", f"Out of {len(df)} total alerts", accent="teal"), unsafe_allow_html=True)
with k2:
    st.markdown(
        kpi_card("Recoverable Loss", f"{total_loss:,.0f} L/d", f"~{total_loss / 1000.0:,.1f} kL/day total", accent="crimson"),
        unsafe_allow_html=True,
    )
with k3:
    st.markdown(
        kpi_card("Immediate Priority", f"{imm_count}", "Zones losing &ge; 25,000 L/day", accent="gold"),
        unsafe_allow_html=True,
    )
with k4:
    st.markdown(
        kpi_card("PRV Savings Potential", f"{total_prv:,.0f} L/d", "Via safe head trimming", accent="green"),
        unsafe_allow_html=True,
    )

# Top-12 horizontal loss chart with 90% CI error bars
top_n = view.head(12).iloc[::-1]
if len(top_n):
    colors = [
        CRIMSON if v >= 25000 else (GOLD if v >= 10000 else TEAL)
        for v in top_n["loss_l_per_day"]
    ]
    err_plus = (top_n["loss_high_l_per_day"] - top_n["loss_l_per_day"]).clip(lower=0)
    err_minus = (top_n["loss_l_per_day"] - top_n["loss_low_l_per_day"]).clip(lower=0)

    fig_bar = go.Figure(
        go.Bar(
            x=top_n["loss_l_per_day"],
            y=[f"{r.zone_id} ({r.priority_node})" for r in top_n.itertuples(index=False)],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            error_x=dict(type="data", symmetric=False, array=err_plus, arrayminus=err_minus, color=SLATE, thickness=1.2),
            hovertemplate="%{y}<br>Est. loss: %{x:,.0f} L/day<extra></extra>",
        )
    )
    fig_bar.update_layout(
        title="Top Flagged Zones by Estimated Daily Loss (L/day, with 90% Bootstrap CI)",
        xaxis_title="Estimated Excess Water Loss (L/day)",
        yaxis_title="",
    )
    style_plotly(fig_bar, height=max(290, 28 * len(top_n) + 95), margin={"l": 150, "r": 24, "t": 46, "b": 44})
    with st.container(border=True):
        st.plotly_chart(fig_bar, width="stretch")

# Clean table display
st.markdown('<div class="ts-section-head">Full Dispatch Queue</div>', unsafe_allow_html=True)
display_df = view.copy()
display_df["Confidence"] = (display_df["confidence"] * 100.0).round(1).astype(str) + "%"
display_df = display_df.rename(
    columns={
        "rank": "Rank",
        "zone_id": "Zone",
        "priority_node": "Primary Node",
        "backup_nodes": "Backup Nodes",
        "loss_l_per_day": "Est. Loss (L/day)",
        "alert_day": "Alert Day",
        "days_since_alert": "Days Open",
        "prv_savings_lpd": "PRV Saving (L/day)",
        "recommended_action": "Recommended Crew Action",
    }
)
cols_show = [
    "Rank",
    "Zone",
    "Primary Node",
    "Backup Nodes",
    "Confidence",
    "Est. Loss (L/day)",
    "Alert Day",
    "Days Open",
    "PRV Saving (L/day)",
    "Recommended Crew Action",
]
cols_show = [c for c in cols_show if c in display_df.columns]
st.dataframe(
    display_df[cols_show],
    width="stretch",
    hide_index=True,
    column_config={
        "Est. Loss (L/day)": st.column_config.NumberColumn(format="%d"),
        "PRV Saving (L/day)": st.column_config.NumberColumn(format="%d"),
    },
)
st.caption(
    "Priority thresholds: Immediate ≥ 25,000 L/day · 48h Dispatch ≥ 10,000 L/day · "
    "Targeted step-test < 10,000 L/day. Palette: crimson = immediate, gold = priority, teal = monitor."
)
