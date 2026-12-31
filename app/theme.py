"""Shared visual design system for TankSense, clean, calm, civic-engineering aesthetic."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

import plotly.graph_objects as go
import streamlit as st

# Anchor all paths to repo root so launching from any working directory works cleanly
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
APP_DIR = REPO_ROOT / "app"
for _p in (str(SRC_DIR), str(APP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# PRD Section 10 palette (refined neutral surfaces + authoritative accents)
NAVY = "#12172B"
NAVY_SOFT = "#1E293B"
TEAL = "#1E9FBF"
TEAL_DARK = "#167B96"
TEAL_SOFT = "#E8F6FA"
GREEN = "#1F8A3F"
GREEN_SOFT = "#E9F6EE"
GOLD = "#C9A227"
GOLD_SOFT = "#FBF5E1"
CRIMSON = "#B83232"
CRIMSON_SOFT = "#FBEAEA"
SLATE = "#64748B"
SLATE_LIGHT = "#94A3B8"
BORDER = "#E2E8F0"
BORDER_STRONG = "#CBD5E1"
BG = "#F5F7FA"
SURFACE = "#FFFFFF"

RESULTS_PATH = REPO_ROOT / "src" / "tanksense" / "eval" / "results" / "results.json"
FIGURES_DIR = REPO_ROOT / "src" / "tanksense" / "eval" / "results" / "figures"
_FULL_TEST_DIR = REPO_ROOT / "data" / "sim" / "test"
DEMO_SPLIT_DIR = REPO_ROOT / "data" / "demo"
# Automatically fall back to compact committed data/demo/ on cloud deployments
TEST_SPLIT_DIR = _FULL_TEST_DIR if (_FULL_TEST_DIR / "manifest.csv").exists() else DEMO_SPLIT_DIR
IS_CLOUD_DEMO = TEST_SPLIT_DIR == DEMO_SPLIT_DIR
VAL_SPLIT_DIR = REPO_ROOT / "data" / "sim" / "val"
INSPECTION_CSV = REPO_ROOT / "src" / "tanksense" / "eval" / "results" / "inspection_list.csv"
PER_SCENARIO_CSV = REPO_ROOT / "src" / "tanksense" / "eval" / "results" / "per_scenario_test.csv"


CUSTOM_CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=Inter:wght@400;500;600;700&display=swap');

:root {{
  --ts-navy: {NAVY};
  --ts-teal: {TEAL};
  --ts-green: {GREEN};
  --ts-gold: {GOLD};
  --ts-crimson: {CRIMSON};
  --ts-slate: {SLATE};
  --ts-border: {BORDER};
  --ts-bg: {BG};
  --ts-surface: {SURFACE};
}}

html, body, [class*="css"] {{
  font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
  color: {NAVY};
}}

.stApp {{
  background-color: {BG};
}}

/* Tighter, cleaner main content container */
.block-container {{
  padding-top: 1.4rem !important;
  padding-bottom: 2.5rem !important;
  padding-left: 2.4rem !important;
  padding-right: 2.4rem !important;
  max-width: 1380px;
}}

/* Subtle sidebar styling */
section[data-testid="stSidebar"] {{
  background-color: {SURFACE} !important;
  border-right: 1px solid {BORDER} !important;
}}

section[data-testid="stSidebar"] > div:first-child {{
  padding-top: 1.1rem;
}}

/* Sidebar navigation items */
[data-testid="stSidebarNav"] a {{
  border-radius: 6px;
  padding: 0.42rem 0.75rem;
  font-size: 0.90rem;
  font-weight: 500;
  color: {NAVY_SOFT};
  transition: background-color 140ms ease, color 140ms ease;
}}
[data-testid="stSidebarNav"] a:hover {{
  background-color: {TEAL_SOFT};
  color: {NAVY};
}}
[data-testid="stSidebarNav"] a[aria-current="page"] {{
  background-color: {TEAL_SOFT};
  color: {TEAL_DARK};
  font-weight: 600;
}}

/* Top simulation disclaimer strip */
.ts-status-bar {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.45rem 0.9rem;
  margin-bottom: 1.15rem;
  background-color: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 6px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  letter-spacing: 0.04em;
  color: {SLATE};
}}
.ts-status-dot {{
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background-color: {GOLD};
  margin-right: 0.5rem;
  vertical-align: middle;
}}
.ts-status-right {{
  color: {NAVY_SOFT};
  font-weight: 500;
}}

/* Editorial page header */
.ts-eyebrow {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: {TEAL_DARK};
  margin-bottom: 0.25rem;
}}
.ts-title {{
  font-size: 1.9rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: {NAVY};
  line-height: 1.18;
  margin: 0 0 0.35rem 0;
}}
.ts-subtitle {{
  font-size: 0.96rem;
  color: {SLATE};
  line-height: 1.5;
  margin: 0 0 1.25rem 0;
  max-width: 780px;
}}

/* Clean architectural card */
.ts-card {{
  background-color: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 1.15rem 1.3rem;
  margin-bottom: 1rem;
}}
.ts-card-tight {{
  background-color: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 0.95rem 1.1rem;
}}
.ts-card-title {{
  font-size: 0.78rem;
  font-weight: 600;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: {SLATE};
  margin-bottom: 0.55rem;
}}

/* KPI Card */
.ts-kpi {{
  background-color: {SURFACE};
  border: 1px solid {BORDER};
  border-radius: 8px;
  padding: 1rem 1.15rem;
  height: 100%;
}}
.ts-kpi-label {{
  font-size: 0.72rem;
  font-weight: 600;
  letter-spacing: 0.07em;
  text-transform: uppercase;
  color: {SLATE};
  margin-bottom: 0.42rem;
}}
.ts-kpi-value {{
  font-size: 1.65rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  font-variant-numeric: tabular-nums;
  color: {NAVY};
  line-height: 1.15;
}}
.ts-kpi-sub {{
  font-size: 0.78rem;
  color: {SLATE};
  margin-top: 0.35rem;
  font-variant-numeric: tabular-nums;
}}

/* Subtle accent top rules on selected KPI cards */
.ts-kpi-teal {{ border-top: 3px solid {TEAL}; }}
.ts-kpi-green {{ border-top: 3px solid {GREEN}; }}
.ts-kpi-gold {{ border-top: 3px solid {GOLD}; }}
.ts-kpi-crimson {{ border-top: 3px solid {CRIMSON}; }}
.ts-kpi-slate {{ border-top: 3px solid {SLATE_LIGHT}; }}

/* Pill badges */
.ts-pill {{
  display: inline-block;
  padding: 0.18rem 0.58rem;
  border-radius: 999px;
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.69rem;
  font-weight: 600;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}}
.ts-pill-green {{ background: {GREEN_SOFT}; color: {GREEN}; }}
.ts-pill-teal {{ background: {TEAL_SOFT}; color: {TEAL_DARK}; }}
.ts-pill-gold {{ background: {GOLD_SOFT}; color: #8D6E0A; }}
.ts-pill-crimson {{ background: {CRIMSON_SOFT}; color: {CRIMSON}; }}
.ts-pill-slate {{ background: #EEF2F6; color: {SLATE}; }}

/* Ranked candidate bar */
.ts-cand-row {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 0.45rem 0;
  border-bottom: 1px solid #F1F5F9;
}}
.ts-cand-row:last-child {{ border-bottom: none; }}
.ts-bar-track {{
  width: 100%;
  height: 6px;
  background-color: #EEF2F6;
  border-radius: 999px;
  overflow: hidden;
  margin-top: 0.25rem;
}}
.ts-bar-fill {{
  height: 100%;
  background-color: {TEAL};
  border-radius: 999px;
}}

/* Evidence bullets */
.ts-bullet-list {{
  margin: 0.4rem 0 0 0;
  padding-left: 1.05rem;
  color: {NAVY_SOFT};
  font-size: 0.87rem;
  line-height: 1.55;
}}
.ts-bullet-list li {{
  margin-bottom: 0.32rem;
}}

/* Section heading */
.ts-section-head {{
  font-size: 1.08rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: {NAVY};
  margin: 1.1rem 0 0.55rem 0;
}}

/* Clean sidebar brand card */
.ts-brand {{
  padding: 0.2rem 0.2rem 0.9rem 0.2rem;
  border-bottom: 1px solid {BORDER};
  margin-bottom: 0.9rem;
}}
.ts-brand-name {{
  font-size: 1.18rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: {NAVY};
}}
.ts-brand-meta {{
  font-family: 'IBM Plex Mono', monospace;
  font-size: 0.68rem;
  color: {SLATE};
  letter-spacing: 0.04em;
  margin-top: 0.15rem;
}}

/* Hide Streamlit footer & menu clutter while keeping sidebar toggle */
#MainMenu {{ visibility: hidden; }}
footer {{ visibility: hidden; }}

/* Refine dataframe styling */
[data-testid="stDataFrame"] {{
  border: 1px solid {BORDER};
  border-radius: 8px;
  overflow: hidden;
}}

/* Refine metric & button look */
.stButton > button, .stDownloadButton > button {{
  border-radius: 6px;
  font-weight: 500;
  font-size: 0.86rem;
  border: 1px solid {BORDER_STRONG};
  transition: all 140ms ease;
}}
.stButton > button:hover, .stDownloadButton > button:hover {{
  border-color: {TEAL};
  color: {TEAL_DARK};
}}
.stButton > button[kind="primary"] {{
  background-color: {NAVY};
  border-color: {NAVY};
  color: #FFFFFF;
}}
.stButton > button[kind="primary"]:hover {{
  background-color: {TEAL_DARK};
  border-color: {TEAL_DARK};
  color: #FFFFFF;
}}

/* Native Streamlit bordered container styled as crisp white card */
[data-testid="stVerticalBlockBorderWrapper"] {{
  background-color: {SURFACE};
  border: 1px solid {BORDER} !important;
  border-radius: 8px !important;
  padding: 0.7rem 0.85rem 0.55rem 0.85rem !important;
  box-shadow: none !important;
}}
</style>
"""


def inject_theme() -> None:
    """Inject TankSense CSS and render the refined sidebar brand footer."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    with st.sidebar:
        st.markdown(
            f"""
            <div class="ts-brand">
              <div style="display:flex;align-items:center;gap:0.55rem;">
                <svg width="26" height="26" viewBox="0 0 28 28" fill="none" xmlns="http://www.w3.org/2000/svg">
                  <rect width="28" height="28" rx="6" fill="{NAVY}"/>
                  <path d="M14 5.5C14 5.5 8.5 11.8 8.5 16.1C8.5 19.14 10.96 21.6 14 21.6C17.04 21.6 19.5 19.14 19.5 16.1C19.5 11.8 14 5.5 14 5.5Z" stroke="{TEAL}" stroke-width="2" fill="none"/>
                  <path d="M11 16.5H17" stroke="{GREEN}" stroke-width="1.8" stroke-linecap="round"/>
                  <circle cx="14" cy="18.6" r="1.2" fill="{GOLD}"/>
                </svg>
                <div>
                  <div class="ts-brand-name">TankSense</div>
                  <div class="ts-brand-meta">TEAM VOIDS · SC-3</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_sidebar_summary(results: Optional[Dict[str, Any]]) -> None:
    """Render compact live benchmark summary in the sidebar."""
    if not results:
        return
    ts_ov = results.get("tanksense", {}).get("overall", {})
    mnf_ov = results.get("mnf", {}).get("overall", {})
    ts_rec = (ts_ov.get("recall_10d") or 0.0) * 100.0
    mnf_rec = (mnf_ov.get("recall_10d") or 0.0) * 100.0
    top3 = (ts_ov.get("top3_within1") or 0.0) * 100.0
    with st.sidebar:
        st.markdown("---")
        st.markdown(
            f"""
            <div style="font-size:0.70rem;font-family:'IBM Plex Mono',monospace;letter-spacing:0.06em;text-transform:uppercase;color:{SLATE};margin-bottom:0.4rem;">
              Frozen Test Benchmark
            </div>
            <div style="font-size:0.83rem;color:{NAVY};line-height:1.65;font-variant-numeric:tabular-nums;">
              <div>Recall (10d): <strong style="color:{TEAL_DARK};">{ts_rec:.1f}%</strong> <span style="color:{SLATE};">vs {mnf_rec:.1f}% MNF</span></div>
              <div>Localise Top-3: <strong style="color:{GREEN};">{top3:.1f}%</strong></div>
              <div>FAR Budget: <strong>&le; 5.0%</strong></div>
            </div>
            <div style="font-size:0.68rem;color:{SLATE};margin-top:0.55rem;line-height:1.4;">
              Active detector:<br/><span style="font-family:'IBM Plex Mono',monospace;color:{NAVY_SOFT};">{results.get("selected_variant", "-")}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_status_bar(right_label: str = "INCURSION 2027 · SURVIVAL CITY · SC-3") -> None:
    """Subtle top disclaimer bar required by PRD Section 10."""
    st.markdown(
        f"""
        <div class="ts-status-bar">
          <div><span class="ts-status-dot"></span>SIMULATED DATA · DECISION SUPPORT ONLY</div>
          <div class="ts-status-right">{right_label}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="ts-eyebrow">{eyebrow}</div>
        <h1 class="ts-title">{title}</h1>
        <p class="ts-subtitle">{subtitle}</p>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(
    label: str,
    value: str,
    sub: str = "",
    accent: str = "teal",
) -> str:
    cls = f"ts-kpi ts-kpi-{accent}"
    sub_html = f'<div class="ts-kpi-sub">{sub}</div>' if sub else ""
    return f"""
    <div class="{cls}">
      <div class="ts-kpi-label">{label}</div>
      <div class="ts-kpi-value">{value}</div>
      {sub_html}
    </div>
    """


def style_plotly(fig: go.Figure, height: int = 340, margin: Optional[dict] = None) -> go.Figure:
    """Apply clean, editorial styling to every Plotly figure with generous title/legend spacing."""
    m = margin or {"l": 56, "r": 24, "t": 72, "b": 46}
    fig.update_layout(
        height=height,
        margin=m,
        paper_bgcolor=SURFACE,
        plot_bgcolor=SURFACE,
        font=dict(family="Inter, sans-serif", color=NAVY, size=12.5),
        title=dict(
            font=dict(family="Inter, sans-serif", color=NAVY, size=14.5),
            x=0.0,
            xanchor="left",
            y=0.96,
            yanchor="top",
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.94)",
            bordercolor=BORDER,
            borderwidth=1,
            font=dict(size=11.0, color=NAVY_SOFT),
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
        ),
        hoverlabel=dict(
            bgcolor=NAVY,
            bordercolor=NAVY,
            font=dict(family="Inter, sans-serif", size=12, color="#FFFFFF"),
        ),
    )
    fig.update_xaxes(
        showgrid=False,
        linecolor=BORDER_STRONG,
        linewidth=1,
        tickfont=dict(color=SLATE, size=11),
        title_font=dict(color=NAVY_SOFT, size=12),
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#EDF2F7",
        gridwidth=1,
        zeroline=False,
        linecolor=BORDER_STRONG,
        linewidth=1,
        tickfont=dict(color=SLATE, size=11),
        title_font=dict(color=NAVY_SOFT, size=12),
    )
    return fig


@st.cache_data(ttl=120)
def load_results() -> Optional[Dict[str, Any]]:
    if not RESULTS_PATH.exists():
        return None
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
