"""
dashboard/views/bottlenecks.py
-------------------------------
Page 5 — Bottleneck Detection
Displays all 6 rule-based alerts, severity heatmap, timeline,
anomaly overlay, and threshold status cards.
"""

from __future__ import annotations

import sys
from pathlib import Path
from collections import Counter

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bottleneck_detector import (
    detect_bottlenecks,
    get_active_alerts,
    bottleneck_summary,
    get_bottleneck_trend_df,
    TRANSFER_EFF_THRESHOLD,
    DISCHARGE_EFF_THRESHOLD,
    CBP_CAPACITY_PCT,
    HHS_SURGE_PCT,
)
from src.utils import apply_chart_theme, COLORS, SEVERITY_COLORS


# ---------------------------------------------------------------------------
# Main render function
# ---------------------------------------------------------------------------

def render(df: pd.DataFrame) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>⚠️ Bottleneck Detection</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Six-rule automated detection engine identifying transfer delays, placement failures,
        backlog accumulation, pipeline slowdowns, and capacity pressure events.
    </p>
    """, unsafe_allow_html=True)

    # ── Run detection ──────────────────────────────────────────────────────────
    all_alerts    = detect_bottlenecks(df)
    active_alerts = get_active_alerts(df)
    summary       = bottleneck_summary(all_alerts)
    trend_df      = get_bottleneck_trend_df(df)

    # ── Top-line KPI cards ─────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        ("Total Alerts",       summary["total"],                              None),
        ("🔴 High",            summary["by_severity"].get("High",   0),       "off"),
        ("🟡 Medium",          summary["by_severity"].get("Medium", 0),       "off"),
        ("🔵 Low",             summary["by_severity"].get("Low",    0),       "off"),
        ("Active (30d)",       len(active_alerts),                            None),
    ]
    for col, (label, value, delta_color) in zip([c1, c2, c3, c4, c5], metrics):
        with col:
            if delta_color:
                st.metric(label, value, delta_color=delta_color)
            else:
                st.metric(label, value)

    # ── Filter by severity ─────────────────────────────────────────────────────
    severity_filter = st.multiselect(
        "Filter by Severity",
        options=["High", "Medium", "Low"],
        default=["High", "Medium", "Low"],
        key="bn_severity_filter",
    )
    rule_filter = st.multiselect(
        "Filter by Rule",
        options=sorted(set(a["issue"] for a in all_alerts)),
        default=sorted(set(a["issue"] for a in all_alerts)),
        key="bn_rule_filter",
    )

    filtered_alerts = [
        a for a in active_alerts
        if a["severity"] in severity_filter and a["issue"] in rule_filter
    ]

    # ── Active Alerts Panel ────────────────────────────────────────────────────
    st.markdown(f"#### 🔔 Active Alerts — Last 30 Days ({len(filtered_alerts)} shown)")

    if not filtered_alerts:
        st.success("✅ No active alerts match the selected filters.")
    else:
        for alert in filtered_alerts[:25]:
            sev   = alert["severity"]
            color = SEVERITY_COLORS.get(sev, "#8B949E")
            icon  = "🔴" if sev == "High" else ("🟡" if sev == "Medium" else "🔵")
            threshold_text = (
                f" | Threshold: **{alert['threshold']}{'%' if isinstance(alert['threshold'], float) else ''}**"
                if alert["threshold"] is not None else ""
            )
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid #21262D;
                        border-left:4px solid {color}; border-radius:10px;
                        padding:16px 20px; margin-bottom:12px;">
                <div style="display:flex; justify-content:space-between; align-items:flex-start; margin-bottom:8px;">
                    <span style="font-weight:700; color:{color}; font-size:15px;">{icon} {alert['issue']}</span>
                    <span style="background:{color}22; color:{color}; border:1px solid {color}44;
                                 border-radius:20px; padding:2px 10px; font-size:11px;
                                 font-weight:600;">{sev}</span>
                </div>
                <div style="color:#8B949E; font-size:12px; margin-bottom:8px;">
                    📅 <b style="color:#C9D1D9;">{alert['date']}</b>
                    &nbsp;|&nbsp; 📊 {alert['metric']}: <b style="color:#E6EDF3;">{alert['value']}</b>
                    {threshold_text}
                </div>
                <div style="color:#C9D1D9; font-size:13px; line-height:1.5;">{alert['detail']}</div>
            </div>
            """, unsafe_allow_html=True)

    # ── Charts row ─────────────────────────────────────────────────────────────
    col_l, col_r = st.columns(2)

    with col_l:
        _render_issue_donut(summary)

    with col_r:
        _render_severity_bar(summary)

    # ── Alert Timeline (stacked bar) ───────────────────────────────────────────
    st.markdown("#### 📅 Bottleneck Alert Timeline — Stacked by Severity")
    if not trend_df.empty:
        fig_t = go.Figure()
        colours = {"High": COLORS["danger"], "Medium": COLORS["warning"], "Low": COLORS["info"]}
        for sev in ["High", "Medium", "Low"]:
            if sev in trend_df.columns:
                fig_t.add_trace(go.Bar(
                    x=trend_df["date"], y=trend_df[sev],
                    name=sev,
                    marker_color=colours[sev],
                    opacity=0.85,
                ))

        # Overlay HHS care population on secondary axis
        fig_t.add_trace(go.Scatter(
            x=df["date"], y=df["hhs_care"],
            name="HHS Population",
            line=dict(color=COLORS["hhs"], width=1.5),
            yaxis="y2",
            opacity=0.6,
        ))

        apply_chart_theme(fig_t, "Daily Alert Count vs HHS Population", height=380)
        fig_t.update_layout(
            barmode="stack",
            yaxis_title="Alert Count",
            hovermode="x unified",
            yaxis2=dict(
                overlaying="y", side="right",
                title="HHS Population",
                showgrid=False,
                color=COLORS["hhs"],
            ),
        )
        st.plotly_chart(fig_t, use_container_width=True)

    # ── Backlog Heatmap ────────────────────────────────────────────────────────
    st.markdown("#### 🗓️ Backlog Heatmap — Month × Day of Week")
    _render_backlog_heatmap(df)

    # ── Threshold Status Cards ─────────────────────────────────────────────────
    st.markdown("#### 🎯 Current Threshold Status")
    _render_threshold_status(df)


# ---------------------------------------------------------------------------
# Sub-render helpers
# ---------------------------------------------------------------------------

def _render_issue_donut(summary: dict) -> None:
    st.markdown("##### Alert Distribution by Rule")
    issue_data = summary["by_issue"]
    if not issue_data:
        st.info("No alerts to display.")
        return

    colours = [
        COLORS["danger"], COLORS["warning"],
        COLORS["info"], COLORS["success"],
        "#9C27B0", "#FF9800",
    ]
    fig = go.Figure(data=[go.Pie(
        labels=list(issue_data.keys()),
        values=list(issue_data.values()),
        hole=0.58,
        marker_colors=colours[:len(issue_data)],
        textinfo="label+percent",
        textfont_size=11,
    )])
    apply_chart_theme(fig, "", height=340)
    fig.update_layout(showlegend=True)
    st.plotly_chart(fig, use_container_width=True)


def _render_severity_bar(summary: dict) -> None:
    st.markdown("##### Alerts by Severity Level")
    sev_data = summary["by_severity"]
    if not sev_data:
        st.info("No alerts to display.")
        return

    fig = go.Figure(go.Bar(
        x=list(sev_data.keys()),
        y=list(sev_data.values()),
        marker_color=[SEVERITY_COLORS.get(k, COLORS["muted"]) for k in sev_data.keys()],
        text=[f"{v:,}" for v in sev_data.values()],
        textposition="outside",
        width=0.5,
    ))
    apply_chart_theme(fig, "", height=340)
    fig.update_layout(yaxis_title="Alert Count", showlegend=False)
    st.plotly_chart(fig, use_container_width=True)


def _render_backlog_heatmap(df: pd.DataFrame) -> None:
    hm = df[["date", "daily_backlog"]].copy()
    hm["month"] = hm["date"].dt.strftime("%Y-%m")
    hm["dow"]   = hm["date"].dt.dayofweek

    pivot = hm.pivot_table(
        index="dow", columns="month",
        values="daily_backlog", aggfunc="mean",
    )
    day_labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns.tolist(),
        y=[day_labels[i] for i in pivot.index.tolist()],
        colorscale="RdYlBu_r",
        colorbar=dict(title="Avg Net<br>Backlog"),
        hovertemplate="Month: %{x}<br>Day: %{y}<br>Avg Backlog: %{z:.1f}<extra></extra>",
    ))
    apply_chart_theme(fig, "", height=300)
    fig.update_layout(xaxis_tickangle=-45)
    st.plotly_chart(fig, use_container_width=True)


def _render_threshold_status(df: pd.DataFrame) -> None:
    latest = df.sort_values("date").iloc[-1]
    peak_cbp = df["cbp_custody"].max()
    peak_hhs = df["hhs_care"].max()

    thresholds = [
        ("Transfer Efficiency",     latest["transfer_efficiency_pct"],            TRANSFER_EFF_THRESHOLD,      "%"),
        ("Discharge Effectiveness", latest["discharge_effectiveness_pct"],        DISCHARGE_EFF_THRESHOLD,     "%"),
        ("CBP vs Peak",             100 * latest["cbp_custody"] / max(1, peak_cbp), CBP_CAPACITY_PCT * 100,   "%"),
        ("HHS vs Peak",             100 * latest["hhs_care"]    / max(1, peak_hhs), HHS_SURGE_PCT * 100,      "%"),
    ]

    cols = st.columns(len(thresholds))
    for col, (label, value, threshold, unit) in zip(cols, thresholds):
        ok     = value >= threshold if label in ("Transfer Efficiency", "Discharge Effectiveness") else value < threshold
        icon   = "✅" if ok else "🚨"
        color  = COLORS["success"] if ok else COLORS["danger"]
        status = "Within Target" if ok else "Breached"
        with col:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid #21262D;
                        border-top:3px solid {color}; border-radius:10px;
                        padding:16px; text-align:center;">
                <div style="font-size:11px; color:#8B949E; margin-bottom:8px;
                             text-transform:uppercase; letter-spacing:0.5px;">{label}</div>
                <div style="font-size:28px; font-weight:800; color:{color};">{value:.1f}{unit}</div>
                <div style="font-size:11px; color:#8B949E; margin-top:6px;">
                    Threshold: {threshold}{unit} &nbsp;{icon}&nbsp; {status}
                </div>
            </div>
            """, unsafe_allow_html=True)
