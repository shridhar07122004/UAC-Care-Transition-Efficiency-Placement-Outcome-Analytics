"""
dashboard/pages/transfer_analysis.py
-------------------------------------
Page 3 — Transfer Analytics
Visualizes daily transfer efficiency, monthly trend, and rolling averages.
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
        <h2>🚚 Transfer Analytics</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Measures the efficiency of CBP → HHS transfers, including daily rates, rolling averages,
        and monthly volume trends.
    </p>
    """, unsafe_allow_html=True)

    # ── KPI summary row ────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Avg Transfer Efficiency", fmt_pct(df["transfer_efficiency_pct"].mean()))
    with c2:
        st.metric("Peak Daily Transfers", f"{df['transferred'].max():,}")
    with c3:
        st.metric("Avg Daily Transfers", f"{df['transferred'].mean():.0f}")
    with c4:
        low_pct = 100 * (df["transfer_efficiency_pct"] < 50).mean()
        st.metric("Days Below 50% Target", fmt_pct(low_pct), delta_color="off")

    # ── Daily Transfer Efficiency with threshold band ───────────────────────────
    st.markdown("#### Daily Transfer Efficiency")
    fig_eff = go.Figure()

    # Threshold fill
    fig_eff.add_hrect(y0=0, y1=50, fillcolor="rgba(255,82,82,0.07)", line_width=0,
                      annotation_text="Below Target Zone", annotation_position="top left")
    fig_eff.add_hline(y=50, line_dash="dash", line_color=COLORS["danger"],
                      annotation_text="50% Target", annotation_position="top right")

    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["transfer_efficiency_pct"],
        name="Daily Transfer Efficiency",
        line=dict(color=COLORS["transfer"], width=1),
        opacity=0.5,
    ))
    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["transfer_eff_ma7"],
        name="7-Day MA", line=dict(color=COLORS["transfer"], width=2.5),
    ))
    fig_eff.add_trace(go.Scatter(
        x=df["date"], y=df["transfer_eff_ma30"],
        name="30-Day MA", line=dict(color=COLORS["secondary"], width=2, dash="dot"),
    ))

    apply_chart_theme(fig_eff, "Daily Transfer Efficiency (%) with Moving Averages", height=400)
    fig_eff.update_layout(yaxis_title="Efficiency (%)", hovermode="x unified")
    st.plotly_chart(fig_eff, use_container_width=True)

    # ── Daily Transfer Volume ──────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        st.markdown("#### Daily Transfer Volume")
        fig_vol = go.Figure()
        fig_vol.add_trace(go.Bar(
            x=df["date"], y=df["transferred"],
            name="Daily Transfers",
            marker_color=COLORS["transfer"],
            opacity=0.6,
        ))
        fig_vol.add_trace(go.Scatter(
            x=df["date"], y=df["transfers_ma14"],
            name="14-Day MA", line=dict(color=COLORS["secondary"], width=2.5),
        ))
        apply_chart_theme(fig_vol, "Daily Transfers & 14-Day Moving Average", height=360)
        fig_vol.update_layout(hovermode="x unified", barmode="overlay")
        st.plotly_chart(fig_vol, use_container_width=True)

    with col_r:
        st.markdown("#### Monthly Transfer Volume")
        fig_monthly = go.Figure()
        fig_monthly.add_trace(go.Bar(
            x=monthly["period"], y=monthly["total_transferred"],
            name="Total Transfers",
            marker_color=COLORS["transfer"],
            text=monthly["total_transferred"].apply(lambda v: f"{v:,.0f}"),
            textposition="outside",
        ))
        fig_monthly.add_trace(go.Scatter(
            x=monthly["period"], y=monthly["avg_transfer_eff"],
            name="Avg Transfer Eff %",
            line=dict(color=COLORS["secondary"], width=2.5),
            yaxis="y2",
            mode="lines+markers",
        ))
        apply_chart_theme(fig_monthly, "Monthly Transfers & Efficiency", height=360)
        fig_monthly.update_layout(
            xaxis_tickangle=-45,
            yaxis2=dict(overlaying="y", side="right", title="Efficiency %",
                        showgrid=False, color=COLORS["secondary"]),
        )
        st.plotly_chart(fig_monthly, use_container_width=True)

    # ── CBP population vs transfers scatter ────────────────────────────────────
    st.markdown("#### Transfer Efficiency vs CBP Population")
    fig_scatter = go.Figure()
    fig_scatter.add_trace(go.Scatter(
        x=df["cbp_custody"], y=df["transfer_efficiency_pct"],
        mode="markers",
        marker=dict(
            color=df["transfer_efficiency_pct"],
            colorscale="Blues",
            size=5, opacity=0.6,
            showscale=True,
            colorbar=dict(title="Eff %"),
        ),
        text=df["date"].dt.strftime("%Y-%m-%d"),
        name="Daily observation",
    ))
    apply_chart_theme(fig_scatter, "Transfer Efficiency vs CBP Custody Population", height=380)
    fig_scatter.update_layout(
        xaxis_title="CBP Custody Population",
        yaxis_title="Transfer Efficiency (%)",
    )
    st.plotly_chart(fig_scatter, use_container_width=True)

    # ── Rolling comparison ─────────────────────────────────────────────────────
    st.markdown("#### Multi-Window Rolling Average Comparison")
    fig_roll = go.Figure()
    for w, col, dash in [(7, "transfer_eff_ma7", "solid"), (14, "transfer_eff_ma14", "dot"), (30, "transfer_eff_ma30", "dash")]:
        if col in df.columns:
            fig_roll.add_trace(go.Scatter(
                x=df["date"], y=df[col],
                name=f"{w}-Day MA",
                line=dict(color=[COLORS["transfer"], COLORS["secondary"], COLORS["accent"]][[7,14,30].index(w)], width=2, dash=dash),
            ))
    apply_chart_theme(fig_roll, "Transfer Efficiency — 7 / 14 / 30-Day Rolling Averages", height=360)
    fig_roll.update_layout(yaxis_title="Efficiency (%)", hovermode="x unified")
    st.plotly_chart(fig_roll, use_container_width=True)
