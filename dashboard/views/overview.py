"""
dashboard/pages/overview.py
---------------------------
Page 1 — Executive Overview
Displays 6 KPI cards, overall trend chart, and KPI summary bar chart.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

import sys
from pathlib import Path
ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.utils import apply_chart_theme, fmt_number, fmt_pct, delta_arrow, COLORS


def render(df: pd.DataFrame, kpis: dict, monthly: pd.DataFrame) -> None:
    # ── Header ────────────────────────────────────────────────────────────────
    st.markdown("""
    <div class="section-title">
        <h2>📊 Executive Overview</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        High-level summary of UAC care pipeline performance, capacity metrics, and operational efficiency.
    </p>
    """, unsafe_allow_html=True)

    # ── KPI Cards — Row 1 ─────────────────────────────────────────────────────
    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Total Apprehensions",
            value=fmt_number(kpis["total_apprehended"]),
            delta=None,
            help="Total children apprehended and placed in CBP custody over the selected period.",
        )
    with col2:
        st.metric(
            label="Total Transfers (CBP → HHS)",
            value=fmt_number(kpis["total_transferred"]),
            help="Total transfers from CBP to HHS care.",
        )
    with col3:
        st.metric(
            label="Total Discharges",
            value=fmt_number(kpis["total_discharged"]),
            help="Total children discharged to sponsors.",
        )

    # ── KPI Cards — Row 2 ─────────────────────────────────────────────────────
    col4, col5, col6 = st.columns(3)

    te_delta = kpis.get("transfer_eff_delta", 0)
    de_delta = kpis.get("discharge_eff_delta", 0)

    with col4:
        st.metric(
            label="Avg Transfer Efficiency",
            value=fmt_pct(kpis["avg_transfer_efficiency"]),
            delta=f"{delta_arrow(te_delta)} {abs(te_delta):.1f}% vs prior 30d",
            delta_color="normal" if te_delta >= 0 else "inverse",
            help="Average ratio of daily transfers to CBP population.",
        )
    with col5:
        st.metric(
            label="Avg Discharge Effectiveness",
            value=fmt_pct(kpis["avg_discharge_effectiveness"]),
            delta=f"{delta_arrow(de_delta)} {abs(de_delta):.1f}% vs prior 30d",
            delta_color="normal" if de_delta >= 0 else "inverse",
            help="Average ratio of daily discharges to HHS population.",
        )
    with col6:
        st.metric(
            label="Current Cumulative Backlog",
            value=fmt_number(kpis["current_backlog"]),
            delta=f"Daily avg: {fmt_number(kpis['avg_daily_backlog'], 1)}",
            delta_color="off",
            help="Net accumulation of unprocessed children (apprehensions minus discharges).",
        )

    # ── Overall Time Series ────────────────────────────────────────────────────
    st.markdown("#### Overall Pipeline Trend")

    fig_trend = go.Figure()

    fig_trend.add_trace(go.Scatter(
        x=df["date"], y=df["apprehended"],
        name="Apprehended", line=dict(color=COLORS["apprehended"], width=1.5),
        fill="tozeroy", fillcolor="rgba(255,82,82,0.05)",
    ))
    fig_trend.add_trace(go.Scatter(
        x=df["date"], y=df["transferred"],
        name="Transferred", line=dict(color=COLORS["transfer"], width=1.5),
    ))
    fig_trend.add_trace(go.Scatter(
        x=df["date"], y=df["hhs_care"],
        name="In HHS Care", line=dict(color=COLORS["hhs"], width=1.5, dash="dot"),
    ))
    fig_trend.add_trace(go.Scatter(
        x=df["date"], y=df["discharged"],
        name="Discharged", line=dict(color=COLORS["discharge"], width=1.5),
    ))

    # Mark anomalies
    if "is_anomaly" in df.columns:
        anomalies = df[df["is_anomaly"]]
        fig_trend.add_trace(go.Scatter(
            x=anomalies["date"], y=anomalies["apprehended"],
            mode="markers", name="Anomaly",
            marker=dict(color=COLORS["anomaly"], size=8, symbol="x"),
        ))

    apply_chart_theme(fig_trend, "Daily UAC Pipeline Flow", height=420)
    fig_trend.update_layout(hovermode="x unified")
    st.plotly_chart(fig_trend, use_container_width=True)

    # ── Monthly KPI Summary ────────────────────────────────────────────────────
    st.markdown("#### Monthly KPI Summary")

    col_left, col_right = st.columns(2)

    with col_left:
        fig_monthly_vol = go.Figure()
        fig_monthly_vol.add_trace(go.Bar(
            x=monthly["period"], y=monthly["total_apprehended"],
            name="Apprehended", marker_color=COLORS["apprehended"],
        ))
        fig_monthly_vol.add_trace(go.Bar(
            x=monthly["period"], y=monthly["total_transferred"],
            name="Transferred", marker_color=COLORS["transfer"],
        ))
        fig_monthly_vol.add_trace(go.Bar(
            x=monthly["period"], y=monthly["total_discharged"],
            name="Discharged", marker_color=COLORS["discharge"],
        ))
        apply_chart_theme(fig_monthly_vol, "Monthly Volume by Stage", height=360)
        fig_monthly_vol.update_layout(barmode="group", xaxis_tickangle=-45)
        st.plotly_chart(fig_monthly_vol, use_container_width=True)

    with col_right:
        fig_eff = go.Figure()
        fig_eff.add_trace(go.Scatter(
            x=monthly["period"], y=monthly["avg_transfer_eff"],
            name="Transfer Efficiency %", line=dict(color=COLORS["transfer"], width=2),
            mode="lines+markers",
        ))
        fig_eff.add_trace(go.Scatter(
            x=monthly["period"], y=monthly["avg_discharge_eff"],
            name="Discharge Effectiveness %", line=dict(color=COLORS["discharge"], width=2),
            mode="lines+markers",
        ))
        fig_eff.add_trace(go.Scatter(
            x=monthly["period"], y=monthly["avg_throughput"],
            name="Throughput Rate %", line=dict(color=COLORS["hhs"], width=2, dash="dot"),
            mode="lines+markers",
        ))
        # Reference lines
        fig_eff.add_hline(y=50, line_dash="dash", line_color=COLORS["danger"],
                          annotation_text="Transfer target 50%", annotation_position="top right")
        fig_eff.add_hline(y=3.5, line_dash="dash", line_color=COLORS["warning"],
                          annotation_text="Discharge target 3.5%", annotation_position="bottom right")
        apply_chart_theme(fig_eff, "Monthly Efficiency KPIs", height=360)
        fig_eff.update_layout(xaxis_tickangle=-45)
        st.plotly_chart(fig_eff, use_container_width=True)

    # ── Cumulative Backlog ────────────────────────────────────────────────────
    st.markdown("#### Cumulative Backlog Accumulation")
    fig_backlog = go.Figure()
    fig_backlog.add_trace(go.Scatter(
        x=df["date"], y=df["cumulative_backlog"],
        name="Cumulative Backlog",
        line=dict(color=COLORS["backlog"], width=2),
        fill="tozeroy", fillcolor="rgba(255,107,53,0.1)",
    ))
    apply_chart_theme(fig_backlog, "Cumulative Unresolved Backlog (Apprehensions − Discharges)", height=300)
    st.plotly_chart(fig_backlog, use_container_width=True)

    # ── Correlation heatmap ───────────────────────────────────────────────────
    st.markdown("#### Correlation Matrix")
    corr_cols = ["apprehended", "transferred", "hhs_care", "discharged", "daily_backlog"]
    corr = df[corr_cols].corr()

    fig_corr = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.columns.tolist(),
        colorscale="Blues",
        text=[[f"{v:.2f}" for v in row] for row in corr.values],
        texttemplate="%{text}",
        showscale=True,
        zmin=-1, zmax=1,
    ))
    apply_chart_theme(fig_corr, "Feature Correlation Matrix", height=380)
    fig_corr.update_layout(xaxis_tickangle=-30)
    st.plotly_chart(fig_corr, use_container_width=True)
