"""TankSense Streamlit Dashboard, Executive Brief & Navigation Entry."""

from __future__ import annotations

import streamlit as st

from theme import (
    BORDER,
    FIGURES_DIR,
    GREEN,
    NAVY,
    NAVY_SOFT,
    SLATE,
    TEAL_DARK,
    inject_theme,
    kpi_card,
    load_results,
    render_page_header,
    render_sidebar_summary,
    render_status_bar,
)

st.set_page_config(
    page_title="TankSense · Leak Intelligence",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme()
results = load_results()
render_sidebar_summary(results)
render_status_bar()

render_page_header(
    eyebrow="Intermittent Water Supply · Leak Intelligence",
    title="TankSense",
    subtitle=(
        "Window-aware leak detection, hydraulic localisation, and daily loss estimation "
        "built for intermittent water supply networks, benchmarked head-to-head against "
        "conventional minimum night flow (MNF) analysis."
    ),
)

if results is None:
    st.error(
        "Evaluation results not found (`src/tanksense/eval/results/results.json`). "
        "Run `python scripts/run_all.py` (or `make all`) to simulate data and compute metrics."
    )
    st.stop()

ts_ov = results["tanksense"]["overall"]
mnf_ov = results["mnf"]["overall"]
ts_rec = (ts_ov.get("recall_10d") or 0.0) * 100.0
mnf_rec = (mnf_ov.get("recall_10d") or 0.0) * 100.0
recall_delta = ts_rec - mnf_rec
ts_top3 = (ts_ov.get("top3_within1") or 0.0) * 100.0
ts_loss = ts_ov.get("loss_median_ape_pct")
mnf_loss = mnf_ov.get("loss_median_ape_pct")
lit_night = results.get("literal_02_04_mnf_mean_lps", 0.0)

# Live benchmark KPI strip (100% sourced from results.json)
c1, c2, c3, c4 = st.columns(4, gap="medium")
with c1:
    sign = "+" if recall_delta >= 0 else ""
    st.markdown(
        kpi_card(
            "Detection Recall (10d)",
            f"{ts_rec:.1f}%",
            f"{sign}{recall_delta:.1f} pts vs MNF ({mnf_rec:.1f}%) at &le;5% FAR",
            accent="teal",
        ),
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        kpi_card(
            "Localisation Top-3 (&le;1 hop)",
            f"{ts_top3:.1f}%",
            f"Mean error {(ts_ov.get('mean_hop_error') or 0):.2f} hops on detected leaks",
            accent="green",
        ),
        unsafe_allow_html=True,
    )
with c3:
    loss_str = f"{ts_loss:.1f}%" if ts_loss is not None else "-"
    mnf_loss_str = f"{mnf_loss:.1f}%" if mnf_loss is not None else "-"
    st.markdown(
        kpi_card(
            "Loss Estimate Error (MAPE)",
            loss_str,
            f"Median abs % error vs {mnf_loss_str} MNF",
            accent="gold",
        ),
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        kpi_card(
            "Literal 02:00–04:00 Flow",
            f"{lit_night:.2f} L/s",
            "Night flow is zero when supply is off",
            accent="slate",
        ),
        unsafe_allow_html=True,
    )

st.markdown('<div class="ts-section-head" style="margin-top:1.45rem;">How TankSense Works</div>', unsafe_allow_html=True)

p1, p2, p3 = st.columns(3, gap="medium")
with p1:
    st.markdown(
        f"""
        <div class="ts-card" style="height:100%;">
          <div class="ts-eyebrow" style="color:{TEAL_DARK};">01 · Detect</div>
          <div style="font-size:1.03rem;font-weight:600;color:{NAVY};margin-bottom:0.4rem;">
            Window-Aware Leak Index
          </div>
          <div style="font-size:0.87rem;color:{NAVY_SOFT};line-height:1.58;">
            Slices each scheduled supply window, skips the household tank-filling surge,
            measures the pressure-normalised floor (<code>Q / P<sup>N1</sup></code>) and fuses
            multi-sensor evidence through a one-sided CUSUM detector.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with p2:
    st.markdown(
        f"""
        <div class="ts-card" style="height:100%;">
          <div class="ts-eyebrow" style="color:{GREEN};">02 · Localise</div>
          <div style="font-size:1.03rem;font-weight:600;color:{NAVY};margin-bottom:0.4rem;">
            Sensitivity-Matrix Matching
          </div>
          <div style="font-size:0.87rem;color:{NAVY_SOFT};line-height:1.58;">
            Compares observed post-alert head-loss residuals across pressure sensors against
            unit-leak forward hydraulic signatures to rank the top 3 candidate nodes with
            relative confidence scores.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with p3:
    st.markdown(
        f"""
        <div class="ts-card" style="height:100%;">
          <div class="ts-eyebrow" style="color:#8D6E0A;">03 · Prioritise</div>
          <div style="font-size:1.03rem;font-weight:600;color:{NAVY};margin-bottom:0.4rem;">
            Loss-Ranked Crew Dispatch
          </div>
          <div style="font-size:0.87rem;color:{NAVY_SOFT};line-height:1.58;">
            Converts the leak-index shift into daily water loss (L/day) with bootstrap
            confidence intervals, then ranks zones by recoverable litres so maintenance teams
            act where impact is highest.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Split lower section: realism figure + quick navigation
left, right = st.columns([1.45, 1.0], gap="medium")
with left:
    fig_path = FIGURES_DIR / "three_day_flow.png"
    with st.container(border=True):
        st.markdown('<div class="ts-card-title">Intermittent Supply Signature (3-Day Sample)</div>', unsafe_allow_html=True)
        if fig_path.exists():
            st.image(str(fig_path), width="stretch")
        else:
            st.info("Run evaluation to generate sample flow figure.")
        st.markdown(
            f'<div style="font-size:0.79rem;color:{SLATE};margin-top:0.25rem;">'
            "Zero flow outside supply windows; sharp tank-filling surge followed by a shifting decay tail."
            "</div>",
            unsafe_allow_html=True,
        )

with right:
    st.markdown(
        f"""
        <div class="ts-card">
          <div class="ts-card-title">Explore the Workspace</div>
          <div style="font-size:0.86rem;color:{NAVY_SOFT};line-height:1.55;margin-bottom:0.75rem;">
            Navigate through each stage of the pipeline using the sidebar or jump straight below.
          </div>
          <div style="border-top:1px solid {BORDER};padding-top:0.65rem;font-size:0.84rem;line-height:1.75;color:{NAVY_SOFT};">
            <div><strong style="color:{NAVY};">1 · Overview</strong>, Inspect a zone's flow, leak index &amp; MNF side by side</div>
            <div><strong style="color:{NAVY};">2 · Alert Detail</strong>, Network map, top-3 nodes, explanation &amp; PRV advice</div>
            <div><strong style="color:{NAVY};">3 · Inspection List</strong>, Loss-ranked dispatch table with CSV export</div>
            <div><strong style="color:{NAVY};">4 · Evaluation</strong>, Test-split benchmark, ROC curve &amp; noise sliders</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2)
    with b1:
        if st.button("Open Zone Overview", type="primary", width="stretch"):
            st.switch_page("pages/1_Overview.py")
    with b2:
        if st.button("Open Evaluation", width="stretch"):
            st.switch_page("pages/4_Evaluation.py")

    val_info = results.get("validation", {})
    st.markdown(
        f"""
        <div class="ts-card-tight" style="margin-top:0.65rem;">
          <div style="font-family:'IBM Plex Mono',monospace;font-size:0.69rem;color:{SLATE};letter-spacing:0.05em;text-transform:uppercase;">
            Active Model (Selected on Validation Split)
          </div>
          <div style="font-size:0.88rem;font-weight:600;color:{NAVY};margin-top:0.2rem;">
            {results.get("selected_label", results.get("selected_variant", "-"))}
          </div>
          <div style="font-size:0.78rem;color:{SLATE};margin-top:0.2rem;font-variant-numeric:tabular-nums;">
            Val n={val_info.get("n_val_leak", 0) + val_info.get("n_val_free", 0)} &middot;
            Test n=200 &middot; Evaluated {results.get("generated_at", "")}
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
