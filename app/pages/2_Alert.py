"""Page 2: Alert Detail, network localisation map, explanation brief, PRV advice, floor zoom."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent / "src"))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from tanksense.core.pipeline import analyze_zone
from tanksense.io.loader import load_single_zone_from_split, load_split_index
from theme import (
    BORDER,
    CRIMSON,
    GOLD,
    GREEN,
    NAVY,
    NAVY_SOFT,
    SLATE,
    TEAL,
    TEAL_DARK,
    TEST_SPLIT_DIR,
    inject_theme,
    load_results,
    render_page_header,
    render_sidebar_summary,
    render_status_bar,
    style_plotly,
)

st.set_page_config(page_title="Alert Detail · TankSense", page_icon="💧", layout="wide")
inject_theme()
results = load_results()
render_sidebar_summary(results)
render_status_bar("PAGE 2 · ALERT DETAIL & LOCALISATION")

render_page_header(
    eyebrow="Root-Cause Diagnostics",
    title="Alert Detail & Network Localisation",
    subtitle=(
        "Hydraulic sensitivity-matrix matching highlights the most probable leak nodes on the "
        "distribution graph, backed by sensor pressure residuals and the extracted tank-aware floor interval."
    ),
)

if results is None or not TEST_SPLIT_DIR.exists():
    st.error("Missing data/results. Run `python scripts/run_all.py`.")
    st.stop()

manifest = load_split_index(TEST_SPLIT_DIR)
showcase = results.get("showcase_zones", {})
selected_variant = results["selected_variant"]
ts_thr = float(results["thresholds"]["ts_5pct_far"])
mnf_thr = float(results["thresholds"]["mnf_5pct_far"])

# Prioritise showcase win zone first for clean recording
default_zone = showcase.get("tanksense_wins", manifest["zone_id"].iloc[0])
all_zones = manifest["zone_id"].tolist()
if default_zone in all_zones:
    all_zones.remove(default_zone)
    all_zones.insert(0, default_zone)


@st.cache_data(ttl=300, show_spinner=False)
def _load_and_analyze(zone_id: str, variant: str, t_thr: float, m_thr: float):
    ds = load_single_zone_from_split(TEST_SPLIT_DIR, zone_id)
    an = analyze_zone(ds, variant=variant, threshold=t_thr, mnf_threshold=m_thr)
    return ds, an


top_c1, top_c2, top_c3 = st.columns([1.8, 1.0, 1.0], gap="medium")
with top_c1:
    zone_id = st.selectbox("Zone to inspect", all_zones)
with top_c2:
    reveal_truth = st.toggle("Reveal ground truth leak", value=False)
with top_c3:
    win_mode = st.selectbox("Floor interval window", ["Alert day morning", "Alert day evening", "Day 10 morning"])

ds, an = _load_and_analyze(zone_id, selected_variant, ts_thr, mnf_thr)
meta = ds.metadata
true_node = int(meta.get("leak_node", -1))
has_leak = bool(meta.get("has_leak", ds.has_leak))

# Build interactive NetworkX-coordinate Plotly map
nodes_df = ds.network_nodes.sort_values("node_id")
edges_df = ds.network_edges
sensors_df = ds.sensors
sensor_node_set = set(sensors_df["node_id"].astype(int).tolist())
sensor_id_by_node = dict(
    zip(sensors_df["node_id"].astype(int), sensors_df["sensor_id"].astype(str), strict=True)
)
pos = {int(r.node_id): (float(r.x), float(r.y)) for r in nodes_df.itertuples(index=False)}

edge_x, edge_y = [], []
for r in edges_df.itertuples(index=False):
    x0, y0 = pos[int(r.from_node)]
    x1, y1 = pos[int(r.to_node)]
    edge_x.extend([x0, x1, None])
    edge_y.extend([y0, y1, None])

top_ids = [t[0] for t in an.loc_detail.top_nodes]
top1_id = top_ids[0] if top_ids else -1

map_col, info_col = st.columns([1.55, 1.0], gap="medium")

with map_col:
    fig_net = go.Figure()
    # Pipe edges
    fig_net.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(color="#CBD5E1", width=2.0),
            hoverinfo="none",
            showlegend=False,
        )
    )

    # Regular consumer nodes coloured by localisation confidence
    nx_list, ny_list, n_conf, n_size, n_text, n_labels = [], [], [], [], [], []
    for r in nodes_df.itertuples(index=False):
        nid = int(r.node_id)
        if nid == 0:
            continue
        conf = float(an.loc_detail.all_node_conf.get(nid, 0.0)) * 100.0
        alpha = float(an.loc_detail.all_node_alpha.get(nid, 0.0))
        x, y = pos[nid]
        nx_list.append(x)
        ny_list.append(y)
        n_conf.append(conf)
        n_size.append(16 + min(int(r.households) * 0.2, 16))
        s_tag = f" · Sensor {sensor_id_by_node[nid]}" if nid in sensor_node_set else ""
        n_text.append(
            f"<b>Node {nid}</b>{s_tag}<br>"
            f"Confidence: {conf:.1f}%<br>"
            f"Est. leak scale: {alpha:.2f} L/s<br>"
            f"Households: {int(r.households)}"
        )
        n_labels.append(str(nid))

    fig_net.add_trace(
        go.Scatter(
            x=nx_list,
            y=ny_list,
            mode="markers+text",
            text=n_labels,
            textposition="middle center",
            textfont=dict(size=9.5, color=NAVY, family="IBM Plex Mono, monospace"),
            hovertext=n_text,
            hoverinfo="text",
            name="Candidate nodes",
            marker=dict(
                size=n_size,
                color=n_conf,
                colorscale=[
                    [0.0, "#EDF2F7"],
                    [0.4, "#B5E3EE"],
                    [0.75, TEAL],
                    [1.0, NAVY],
                ],
                showscale=True,
                colorbar=dict(
                    title=dict(text="Conf. %", font=dict(size=11, color=SLATE)),
                    thickness=12,
                    len=0.6,
                    x=1.01,
                    tickfont=dict(size=10, color=SLATE),
                ),
                line=dict(width=1.4, color="#FFFFFF"),
            ),
        )
    )

    # Highlight Top-3 predicted nodes with crisp teal outer rings
    if top_ids:
        tx = [pos[i][0] for i in top_ids]
        ty = [pos[i][1] for i in top_ids]
        fig_net.add_trace(
            go.Scatter(
                x=tx,
                y=ty,
                mode="markers",
                name="Top-3 predicted",
                marker=dict(
                    size=[32, 28, 26][: len(tx)],
                    color="rgba(0,0,0,0)",
                    line=dict(width=[2.8, 2.0, 1.8][: len(tx)], color=TEAL_DARK),
                ),
                hoverinfo="skip",
            )
        )

    # Inlet node 0
    fig_net.add_trace(
        go.Scatter(
            x=[pos[0][0]],
            y=[pos[0][1]],
            mode="markers+text",
            text=["IN"],
            textposition="bottom center",
            textfont=dict(size=10, color=NAVY, family="IBM Plex Mono, monospace"),
            name="Inlet (N0)",
            marker=dict(symbol="square", size=19, color=NAVY, line=dict(width=2, color="#FFFFFF")),
            hovertemplate="<b>Inlet Node 0</b><extra></extra>",
        )
    )

    # Pressure sensors (subtle gold diamonds offset slightly or overlaid as ring)
    sx = [pos[int(n)][0] for n in sensors_df["node_id"]]
    sy = [pos[int(n)][1] for n in sensors_df["node_id"]]
    stxt = [
        f"Sensor {sid} @ Node {int(nid)}"
        for sid, nid in zip(sensors_df["sensor_id"], sensors_df["node_id"], strict=True)
    ]
    fig_net.add_trace(
        go.Scatter(
            x=sx,
            y=sy,
            mode="markers",
            name="Pressure sensors",
            hovertext=stxt,
            hoverinfo="text",
            marker=dict(
                symbol="diamond",
                size=11,
                color=GOLD,
                line=dict(width=1.4, color=NAVY),
            ),
        )
    )

    # Optional Ground Truth toggle
    if reveal_truth and has_leak and true_node in pos:
        fig_net.add_trace(
            go.Scatter(
                x=[pos[true_node][0]],
                y=[pos[true_node][1]],
                mode="markers+text",
                text=[f"TRUE N{true_node}"],
                textposition="top center",
                textfont=dict(size=10.5, color=CRIMSON, family="IBM Plex Mono, monospace"),
                name="Ground truth leak",
                marker=dict(
                    symbol="circle-open",
                    size=40,
                    color=CRIMSON,
                    line=dict(width=3, color=CRIMSON),
                ),
                hovertemplate=f"<b>Ground Truth Leak: Node {true_node}</b><extra></extra>",
            )
        )

    fig_net.update_layout(
        title=f"Distribution Network Map, {zone_id} (Top-1: Node {top1_id})",
    )
    style_plotly(fig_net, height=505, margin={"l": 18, "r": 55, "t": 54, "b": 56})
    fig_net.update_layout(
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.02,
            xanchor="center",
            x=0.5,
            font=dict(size=11.0, color=NAVY_SOFT),
        )
    )
    fig_net.update_xaxes(showgrid=False, zeroline=False, showticklabels=False, showline=False, title="")
    fig_net.update_yaxes(
        showgrid=False, zeroline=False, showticklabels=False, showline=False, title="",
        scaleanchor="x", scaleratio=1,
    )
    with st.container(border=True):
        st.plotly_chart(fig_net, width="stretch")

with info_col:
    # Alert Explanation Card
    badge_cls = "ts-pill-green" if an.alert is not None else "ts-pill-slate"
    badge_txt = f"ALERT · DAY {an.alert.alert_day}" if an.alert is not None else "NO ACTIVE ALERT"
    bullets_html = "".join(f"<li>{b}</li>" for b in an.explanation.detail_bullets)
    st.markdown(
        f"""
        <div class="ts-card">
          <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:0.55rem;">
            <span class="ts-card-title" style="margin:0;">Alert Explanation</span>
            <span class="ts-pill {badge_cls}">{badge_txt}</span>
          </div>
          <div style="font-size:0.90rem;font-weight:500;color:{NAVY};line-height:1.5;margin-bottom:0.55rem;">
            {an.explanation.headline}
          </div>
          <ul class="ts-bullet-list">{bullets_html}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Top-3 Ranked Candidate Nodes Card
    cands_html = ""
    for rank, (nid, _rss, conf) in enumerate(an.loc_detail.top_nodes, start=1):
        pct = conf * 100.0
        tag = ""
        if reveal_truth and has_leak and nid == true_node:
            tag = ' <span class="ts-pill ts-pill-green" style="margin-left:0.4rem;">EXACT</span>'
        cands_html += f"""
        <div class="ts-cand-row">
          <div style="width:100%;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <span style="font-size:0.88rem;font-weight:600;color:{NAVY};">#{rank} &middot; Node {nid}{tag}</span>
              <span style="font-family:'IBM Plex Mono',monospace;font-size:0.80rem;color:{TEAL_DARK};">{pct:.1f}%</span>
            </div>
            <div class="ts-bar-track"><div class="ts-bar-fill" style="width:{min(max(pct, 4.0), 100.0):.1f}%;"></div></div>
          </div>
        </div>
        """
    st.markdown(
        f"""
        <div class="ts-card">
          <div class="ts-card-title">Top-3 Localised Nodes</div>
          {cands_html}
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Bonus PRV Pressure Management Card
    pr = an.pressure_rec
    st.markdown(
        f"""
        <div class="ts-card" style="border-left:3px solid {GREEN};">
          <div class="ts-card-title" style="color:{GREEN};">Pressure Management Advisory (Bonus)</div>
          <div style="font-size:0.86rem;color:{NAVY_SOFT};line-height:1.5;">
            {pr.summary}
          </div>
          <div style="display:flex;gap:1.2rem;margin-top:0.55rem;padding-top:0.5rem;border-top:1px solid {BORDER};font-family:'IBM Plex Mono',monospace;font-size:0.78rem;">
            <span>Head: <strong>{pr.current_mean_head_m:.1f} → {pr.recommended_head_m:.1f} m</strong></span>
            <span>Save: <strong style="color:{GREEN};">~{pr.estimated_daily_savings_l:,.0f} L/d</strong></span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Bottom full-width: Tank-aware Floor Interval Extraction plot
target_day = an.alert.alert_day if an.alert is not None else 20
if win_mode == "Day 10 morning":
    target_day, target_morn = 10, True
elif win_mode == "Alert day evening":
    target_morn = False
else:
    target_morn = True

sel_win = next(
    (w for w in an.windows if w.day_index == target_day and w.is_morning == target_morn),
    an.windows[-1],
)
sel_floor = next(
    (f for f in an.floors if f.day_index == sel_win.day_index and f.window_idx == sel_win.window_idx),
    an.floors[-1],
)

fig_fl = go.Figure()
n_pts = len(sel_win.timestamps)
skip_idx = min(int(np.floor(n_pts * 0.3)), max(n_pts - 6, 0))
surge_end_ts = sel_win.timestamps[skip_idx]

# Shaded skipped filling surge
fig_fl.add_vrect(
    x0=sel_win.timestamps[0],
    x1=surge_end_ts,
    fillcolor="#94A3B8",
    opacity=0.11,
    line_width=0,
    annotation_text="Skipped surge (first 30%)",
    annotation_position="top left",
    annotation_font=dict(size=10.5, color=SLATE),
)
# Shaded extracted 30-min floor interval
fig_fl.add_vrect(
    x0=sel_floor.t0,
    x1=sel_floor.t1,
    fillcolor=TEAL,
    opacity=0.22,
    line_width=1.2,
    line_color=TEAL_DARK,
    annotation_text=f"Floor ({sel_floor.q:.2f} L/s)",
    annotation_position="top right",
    annotation_font=dict(size=10.5, color=TEAL_DARK),
)

fig_fl.add_trace(
    go.Scatter(
        x=sel_win.timestamps,
        y=sel_win.flow,
        mode="lines+markers",
        name="Inlet flow (5-min step)",
        line=dict(color=NAVY, width=2.0),
        marker=dict(size=4.5, color=NAVY),
        hovertemplate="%{x|%H:%M}<br>Flow: %{y:.2f} L/s<extra></extra>",
    )
)
fig_fl.add_trace(
    go.Scatter(
        x=sel_win.timestamps,
        y=sel_win.inlet_pressure,
        mode="lines",
        name="Inlet pressure (m)",
        yaxis="y2",
        line=dict(color=GOLD, width=1.6, dash="dash"),
        hovertemplate="%{x|%H:%M}<br>Head: %{y:.1f} m<extra></extra>",
    )
)

fig_fl.update_layout(
    title=(
        f"Tank-Aware Floor Extraction, Day {sel_win.day_index} "
        f"({'Morning' if sel_win.is_morning else 'Evening'} Window) · "
        f"Saturation Score: {sel_floor.saturation:.2f} · Q_floor={sel_floor.q:.2f} L/s · P_floor={sel_floor.p:.1f} m"
    ),
    xaxis_title="Time inside supply window",
    yaxis_title="Inlet Flow (L/s)",
    yaxis2=dict(
        title="Inlet Pressure (m)",
        overlaying="y",
        side="right",
        showgrid=False,
        tickfont=dict(color="#8D6E0A", size=11),
        title_font=dict(color="#8D6E0A", size=12),
    ),
)
style_plotly(fig_fl, height=310)
with st.container(border=True):
    st.plotly_chart(fig_fl, width="stretch")

# Sensor head-loss residual mini table
st.markdown('<div class="ts-section-head">Sensor Head-Loss Residuals Driving Localisation</div>', unsafe_allow_html=True)
sr_rows = [
    {
        "Sensor": sid,
        "Node": f"N{nid}",
        "Mean Head-Loss Change (m)": round(res, 4),
        "Role": "Strongest signal" if i == 0 else "Supporting",
    }
    for i, (sid, nid, res) in enumerate(an.loc_detail.sensor_contributions)
]
st.dataframe(pd.DataFrame(sr_rows), width="stretch", hide_index=True)
