"""
dashboard/pages/pipeline.py
---------------------------
Page 2 — Care Pipeline
Displays an interactive Sankey diagram of the full UAC pipeline flow,
plus conversion rates and throughput metrics.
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

from src.utils import apply_chart_theme, fmt_number, fmt_pct, COLORS


def render(df: pd.DataFrame, kpis: dict) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>🔄 Care Pipeline Flow</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        End-to-end visualization of the UAC pipeline: Apprehension → CBP Custody → HHS Care → Sponsor Placement.
    </p>
    """, unsafe_allow_html=True)

    # ── Aggregate pipeline volumes ─────────────────────────────────────────────
    total_apprehended = int(df["apprehended"].sum())
    total_cbp_avg     = int(df["cbp_custody"].mean())
    total_transferred = int(df["transferred"].sum())
    total_hhs_avg     = int(df["hhs_care"].mean())
    total_discharged  = int(df["discharged"].sum())
    not_transferred   = max(0, total_apprehended - total_transferred)
    not_discharged    = max(0, total_transferred - total_discharged)

    # ── Sankey Diagram ─────────────────────────────────────────────────────────
    # Nodes: 0=Apprehended, 1=CBP Custody, 2=Transferred to HHS, 3=HHS Care, 4=Discharged, 5=Still in CBP, 6=Still in HHS
    node_labels = [
        "Apprehended",
        "CBP Custody",
        "Transferred → HHS",
        "HHS Care",
        "Sponsor Placement ✓",
        "Remaining in CBP",
        "Remaining in HHS",
    ]
    node_colors = [
        COLORS["apprehended"],
        "#FF7043",
        COLORS["transfer"],
        COLORS["hhs"],
        COLORS["discharge"],
        COLORS["muted"],
        COLORS["muted"],
    ]

    fig_sankey = go.Figure(data=[go.Sankey(
        arrangement="snap",
        node=dict(
            pad=20,
            thickness=24,
            line=dict(color="#21262D", width=0.5),
            label=node_labels,
            color=node_colors,
        ),
        link=dict(
            source=[0, 1, 2, 3, 1, 3],
            target=[1, 2, 3, 4, 5, 6],
            value=[
                total_apprehended,
                total_transferred,
                total_transferred,
                total_discharged,
                max(1, not_transferred),
                max(1, not_discharged),
            ],
            color=[
                "rgba(255,82,82,0.25)",
                "rgba(30,144,255,0.25)",
                "rgba(30,144,255,0.25)",
                "rgba(0,230,118,0.25)",
                "rgba(96,125,139,0.15)",
                "rgba(96,125,139,0.15)",
            ],
            label=[
                f"All Apprehensions: {fmt_number(total_apprehended)}",
                f"Transferred: {fmt_number(total_transferred)}",
                f"Entered HHS Care: {fmt_number(total_transferred)}",
                f"Discharged to Sponsors: {fmt_number(total_discharged)}",
                f"Still in CBP: {fmt_number(not_transferred)}",
                f"Still in HHS: {fmt_number(not_discharged)}",
            ],
        ),
    )])

    apply_chart_theme(fig_sankey, "UAC Care Transition Pipeline — Full Flow", height=500)
    st.plotly_chart(fig_sankey, use_container_width=True)

    # ── Conversion Rate Cards ──────────────────────────────────────────────────
    st.markdown("#### Pipeline Conversion Rates")
    c1, c2, c3, c4 = st.columns(4)

    cbp_conv  = 100 * total_transferred / max(1, total_apprehended)
    hhs_conv  = 100 * total_discharged  / max(1, total_transferred)
    end2end   = 100 * total_discharged  / max(1, total_apprehended)
    retention = 100 * (total_apprehended - total_discharged) / max(1, total_apprehended)

    with c1:
        st.metric("CBP → HHS Conversion", fmt_pct(cbp_conv),
                  help="% of apprehended children transferred to HHS")
    with c2:
        st.metric("HHS → Sponsor Conversion", fmt_pct(hhs_conv),
                  help="% of HHS-admitted children discharged to sponsors")
    with c3:
        st.metric("End-to-End Throughput", fmt_pct(end2end),
                  help="% of apprehended children fully placed with sponsors")
    with c4:
        st.metric("System Retention Rate", fmt_pct(retention),
                  help="% of children still in system (not yet placed)")

    # ── Population Waterfall ───────────────────────────────────────────────────
    st.markdown("#### Pipeline Stage Volumes (Waterfall)")

    fig_wf = go.Figure(go.Waterfall(
        name="Children",
        orientation="v",
        measure=["absolute", "relative", "relative", "relative", "total"],
        x=["Apprehended", "Transferred out", "Still in CBP", "Discharged to Sponsor", "Net in System"],
        y=[
            total_apprehended,
            -total_transferred,
            -(not_transferred),
            -total_discharged,
            (total_apprehended - total_discharged),
        ],
        text=[
            fmt_number(total_apprehended),
            f"-{fmt_number(total_transferred)}",
            f"-{fmt_number(not_transferred)}",
            f"-{fmt_number(total_discharged)}",
            fmt_number(total_apprehended - total_discharged),
        ],
        textposition="outside",
        decreasing=dict(marker_color=COLORS["discharge"]),
        increasing=dict(marker_color=COLORS["apprehended"]),
        totals=dict(marker_color=COLORS["warning"]),
        connector=dict(line=dict(color=COLORS["grid"], width=1)),
    ))
    apply_chart_theme(fig_wf, "Cumulative Pipeline Volume Breakdown", height=380)
    st.plotly_chart(fig_wf, use_container_width=True)

    # ── Daily CBP vs HHS Population ────────────────────────────────────────────
    st.markdown("#### Daily Population in CBP & HHS Care")
    fig_pop = go.Figure()
    fig_pop.add_trace(go.Scatter(
        x=df["date"], y=df["cbp_custody"],
        name="CBP Population", fill="tozeroy",
        line=dict(color=COLORS["apprehended"], width=1.5),
        fillcolor="rgba(255,82,82,0.08)",
    ))
    fig_pop.add_trace(go.Scatter(
        x=df["date"], y=df["hhs_care"],
        name="HHS Population", fill="tozeroy",
        line=dict(color=COLORS["hhs"], width=1.5),
        fillcolor="rgba(255,215,64,0.08)",
    ))
    apply_chart_theme(fig_pop, "Active Population by Care Stage", height=340)
    fig_pop.update_layout(hovermode="x unified")
    st.plotly_chart(fig_pop, use_container_width=True)
