"""Visual identity (dark navy / charcoal / cyan, orange warnings, red critical) + small UI helpers."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

NAVY, PANEL, PANEL2 = "#0b1220", "#121c33", "#18243f"
CYAN, BLUE, ORANGE, RED, GREEN, MUTED, TEXT = "#22d3ee", "#3b82f6", "#f59e0b", "#ef4444", "#34d399", "#8fa3c2", "#e6edf7"
RISK_COLORS = {"Low": "#475a7a", "Moderate": "#3b82f6", "Elevated": "#f59e0b", "High": "#f97316", "Critical": "#ef4444"}
TYPE_COLORS = {"normal": "#3b82f6", "fake": "#f59e0b", "bot": "#ef4444", "spam": "#a855f7", "coordinated": "#22d3ee"}

pio.templates["trustgraph"] = go.layout.Template(layout=dict(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=TEXT, family="Inter, Helvetica, Arial"),
    colorway=[CYAN, BLUE, ORANGE, RED, "#a855f7", GREEN, "#f472b6", "#94a3b8"],
    xaxis=dict(gridcolor="#1f2d4d", zerolinecolor="#1f2d4d"), yaxis=dict(gridcolor="#1f2d4d", zerolinecolor="#1f2d4d"),
    margin=dict(l=40, r=20, t=50, b=40), legend=dict(bgcolor="rgba(0,0,0,0)")))
pio.templates.default = "trustgraph"

CSS = f"""
<style>
.block-container {{padding-top: 1.6rem; max-width: 1400px;}}
h1, h2, h3 {{letter-spacing: -0.01em;}}
.tg-title {{font-size: 2.1rem; font-weight: 800; letter-spacing: .12em; color: {CYAN}; margin: 0;}}
.tg-sub {{color: {MUTED}; margin: 0 0 1.1rem 0; font-size: 1rem;}}
.tg-card {{background: linear-gradient(160deg, {PANEL} 0%, {PANEL2} 100%); border: 1px solid #22335a; border-radius: 12px;
          padding: 14px 16px; margin-bottom: 10px; height: 100%;}}
.tg-card .label {{color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .08em;}}
.tg-card .value {{font-size: 1.65rem; font-weight: 700; color: {TEXT}; line-height: 1.25;}}
.tg-card .sub {{color: {MUTED}; font-size: .78rem;}}
.tg-card.warn {{border-left: 4px solid {ORANGE};}} .tg-card.crit {{border-left: 4px solid {RED};}} .tg-card.ok {{border-left: 4px solid {CYAN};}}
.tg-pill {{display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; color: #fff;}}
.tg-note {{background: {PANEL}; border-left: 3px solid {CYAN}; padding: 10px 14px; border-radius: 6px; color: {MUTED}; font-size: .88rem; margin: 6px 0 14px;}}
.tg-warn {{background: #2a1f0b; border-left: 3px solid {ORANGE}; padding: 10px 14px; border-radius: 6px; color: #fcd9a0; font-size: .88rem; margin: 6px 0 14px;}}
[data-testid="stSidebar"] {{background: {PANEL};}}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    inject_css()
    st.markdown(f"<h2 style='margin-bottom:0'>{title}</h2><p class='tg-sub'>{subtitle}</p>", unsafe_allow_html=True)


def kpi(label: str, value, sub: str = "", tone: str = "ok") -> str:
    return f"<div class='tg-card {tone}'><div class='label'>{label}</div><div class='value'>{value}</div><div class='sub'>{sub}</div></div>"


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, it in zip(cols, items):
        col.markdown(kpi(*it), unsafe_allow_html=True)


def pill(level: str) -> str:
    return f"<span class='tg-pill' style='background:{RISK_COLORS.get(level, '#475a7a')}'>{level}</span>"


def note(text: str, warn: bool = False) -> None:
    st.markdown(f"<div class='{'tg-warn' if warn else 'tg-note'}'>{text}</div>", unsafe_allow_html=True)


def plot(fig, key=None, **kw):
    """st.plotly_chart across Streamlit versions (width='stretch' is the new spelling of use_container_width)."""
    try:
        return st.plotly_chart(fig, width="stretch", key=key, **kw)
    except TypeError:
        return st.plotly_chart(fig, use_container_width=True, key=key, **kw)


def table(df, key=None, **kw):
    try:
        return st.dataframe(df, width="stretch", key=key, **kw)
    except TypeError:
        return st.dataframe(df, use_container_width=True, key=key, **kw)
