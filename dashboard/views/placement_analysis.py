"""
dashboard/pages/placement_analysis.py
--------------------------------------
Page 4 — Placement Outcomes
Visualizes discharge effectiveness, outcome stability, and monthly placement trends.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import apply_chart_theme, fmt_pct, COLORS


def render(df: pd.DataFrame, monthly: pd.DataFrame) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>🏠 Placement Outcomes</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Evaluates sponsor placement effectiveness, discharge velocity, and outcome consistency
        across the HHS care phase.
    </p>
    """, unsafe_allow_html=True)

    # ── Summary metrics ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Avg Discharge Effectiveness", fmt_pct(df["discharge_effectiveness_pct"].mean()))
    with c2:
        st.metric("Peak Daily Discharges", f"{df['discharged'].max():,}")
    with c3:
        st.metric("Avg Outcome Stability", f"{df['outcome_stability'].mean():.3f}",
                  help="Lower = more stable outcomes (std dev of discharge effectiveness)")
    with c4:
        low_pct = 100 * (df["discharge_effectiveness_pct"] < 3.5).mean()
        st.metric("Days Below 3.5% Target", fmt_pct(low_pct), delta_color="off")

    # ── Discharge Effectiveness Time Series ────────────────────────────────────
    st.markdown("#### Daily Discharge Effectiveness")
    fig_eff = go.Figure()

    fig_eff.add_hrect(y0=0, y1=3.5, fillcolor="rgba(255,82,82,0.07)", line_width=0,
                      annotation_text="Below Target Zone", annotation_position="top left")
    fig_eff.add_hline(y=3.5, line_dash="dash", line_color=COLORS["danger"],
                      annotation_text="3.5% Target", annotation_position="top right")

    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["discharge_effectiveness_pct"],
        name="Daily Discharge Eff.", line=dict(color=COLORS["discharge"], width=1), opacity=0.45,
    ))
    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["discharge_eff_ma7"],
        name="7-Day MA", line=dict(color=COLORS["discharge"], width=2.5),
    ))
    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["discharge_eff_ma30"],
        name="30-Day MA", line=dict(color=COLORS["success"], width=2, dash="dot"),
    ))

    apply_chart_theme(fig_eff, "Daily Discharge Effectiveness (%) with Moving Averages", height=400)
    fig_eff.update_layout(yaxis_title="Effectiveness (%)", hovermode="x unified")
    st.plotly_chart(fig_eff, use_container_width=True)

    # ── Outcome Stability ──────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Outcome Stability (7-Day Rolling Std Dev)")
        fig_stab = go.Figure()
        fig_stab.add_trace(go.Scatter(
            x=df["date"], y=df["outcome_stability"],
            name="Outcome Stability",
            fill="tozeroy",
            line=dict(color=COLORS["warning"], width=1.5),
            fillcolor="rgba(255,215,64,0.08)",
        ))
        apply_chart_theme(fig_stab, "Placement Outcome Variability (Lower = More Stable)", height=360)
        fig_stab.update_layout(yaxis_title="Std Dev")
        st.plotly_chart(fig_stab, use_container_width=True)

    with col_r:
        st.markdown("#### Monthly Placement Trend")
        fig_m = go.Figure()
        fig_m.add_trace(go.Bar(
            x=monthly["period"], y=monthly["total_discharged"],
            name="Total Discharges",
            marker_color=COLORS["discharge"],
            text=monthly["total_discharged"].apply(lambda v: f"{v:,.0f}"),
            textposition="outside",
        ))
        fig_m.add_trace(go.Scatter(
            x=monthly["period"], y=monthly["avg_discharge_eff"],
            name="Avg Discharge Eff %",
            line=dict(color=COLORS["warning"], width=2.5),
            yaxis="y2",
            mode="lines+markers",
        ))
        apply_chart_theme(fig_m, "Monthly Discharges & Effectiveness", height=360)
        fig_m.update_layout(
            xaxis_tickangle=-45,
            yaxis2=dict(overlaying="y", side="right", title="Effectiveness %",
                        showgrid=False, color=COLORS["warning"]),
        )
        st.plotly_chart(fig_m, use_container_width=True)

    # ── Discharge vs HHS Population scatter ───────────────────────────────────
    st.markdown("#### Discharge Rate vs HHS Population")
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=df["hhs_care"], y=df["discharge_effectiveness_pct"],
        mode="markers",
        marker=dict(
            color=df["discharge_effectiveness_pct"],
            colorscale="Greens",
            size=5, opacity=0.6,
            showscale=True,
            colorbar=dict(title="Eff %"),
        ),
        text=df["date"].dt.strftime("%Y-%m-%d"),
        name="Daily observation",
    ))
    apply_chart_theme(fig_scatter, "Discharge Effectiveness vs HHS Care Population", height=380)
    fig_scatter.update_layout(
        xaxis_title="HHS Population",
        yaxis_title="Discharge Effectiveness (%)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Throughput Rate ────────────────────────────────────────────────────────
    st.markdown("#### End-to-End Throughput Rate")
    fig_tp = go.Figure()
    fig_tp.add_trace(go.Scatter(
        x=df["date"], y=df["throughput_rate_pct"],
        name="Throughput %", line=dict(color=COLORS["accent"], width=1), opacity=0.4,
    ))
    fig_tp.add_trace(go.Scatter(
        x=df["date"], y=df["apprehended_ma30"],
        name="Apprehended 30-Day MA", line=dict(color=COLORS["apprehended"], width=1.5, dash="dot"),
        yaxis="y2",
    ))
    apply_chart_theme(fig_tp, "Pipeline Throughput Rate (Discharges / Apprehensions)", height=360)
    fig_tp.update_layout(
        yaxis_title="Throughput (%)",
        hovermode="x unified",
        yaxis2=dict(overlaying="y", side="right", title="Apprehended (30-Day MA)",
                    showgrid=False, color=COLORS["apprehended"]),
    )
    st.plotly_chart(fig_tp, use_container_width=True)
