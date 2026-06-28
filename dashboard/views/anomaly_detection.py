"""
dashboard/views/anomaly_detection.py
--------------------------------------
Page 5b — Anomaly Detection (Isolation Forest)
Renders anomaly scatter, score distribution, band breakdown,
anomaly label wordcloud table, and critical event drilldown.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.anomaly_detector import get_anomaly_summary, get_anomaly_table
from src.utils import apply_chart_theme, fmt_number, COLORS


BAND_COLORS = {
    "Critical": "#FF4444",
    "Moderate": "#FFB300",
    "Normal":   "#30363D",
}


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(df: pd.DataFrame) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>🔬 Anomaly Detection — Isolation Forest</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Unsupervised anomaly detection using Isolation Forest (n_estimators=300, contamination=5%).
        Detects statistically unusual operational events across 6 feature dimensions:
        transfer efficiency, discharge effectiveness, throughput, daily backlog,
        CBP population, and HHS care population.
    </p>
    """, unsafe_allow_html=True)

    # ── Guard: check anomaly columns exist ────────────────────────────────────
    if "is_anomaly" not in df.columns:
        st.warning("Anomaly detection results not found. Please re-run the pipeline.")
        return

    summary = get_anomaly_summary(df)
    anomaly_table = get_anomaly_table(df)

    # ── Summary Cards ─────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    bands = summary.get("bands", {})
    metrics_list = [
        ("Total Records",        summary["total_rows"],       None),
        ("Anomalies Detected",   summary["total_anomalies"],  None),
        ("Anomaly Rate",         f"{summary['pct_anomalies']}%", None),
        ("🔴 Critical Band",     bands.get("Critical", 0),    None),
        ("🟡 Moderate Band",     bands.get("Moderate", 0),    None),
    ]
    for col, (label, value, _) in zip([c1, c2, c3, c4, c5], metrics_list):
        with col:
            st.metric(label, value)

    # ── Anomaly Scatter Plots ─────────────────────────────────────────────────
    st.markdown("#### 📊 Anomaly Overlay on Key Metrics")
    _render_anomaly_scatter(df)

    # ── Anomaly Score Distribution ─────────────────────────────────────────────
    st.markdown("#### 📈 Anomaly Score Distribution")
    col_score, col_band = st.columns(2)
    with col_score:
        _render_score_distribution(df)
    with col_band:
        _render_band_breakdown(bands)

    # ── Critical Anomaly Drilldown ─────────────────────────────────────────────
    st.markdown("#### 🔍 Top Anomaly Records (Most Unusual Events)")
    if anomaly_table.empty:
        st.info("No anomaly records to display.")
    else:
        _render_anomaly_table(anomaly_table)

    # ── Monthly Anomaly Count ──────────────────────────────────────────────────
    st.markdown("#### 📅 Monthly Anomaly Count")
    _render_monthly_anomaly_bar(df)

    # ── Feature Correlation with Anomaly Score ─────────────────────────────────
    st.markdown("#### 🔗 Feature Correlations with Anomaly Score")
    _render_feature_correlation(df)


# ---------------------------------------------------------------------------
# Sub-renders
# ---------------------------------------------------------------------------

def _render_anomaly_scatter(df: pd.DataFrame) -> None:
    """Overlay anomaly points on transfer efficiency and HHS care timeseries."""
    normal    = df[~df["is_anomaly"]]
    anomalies = df[df["is_anomaly"]]

    col_l, col_r = st.columns(2)

    for col, y_col, label, color in [
        (col_l, "transfer_efficiency_pct", "Transfer Efficiency (%)", COLORS["transfer"]),
        (col_r, "hhs_care",                "HHS Care Population",     COLORS["hhs"]),
    ]:
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=normal["date"], y=normal[y_col],
            mode="lines",
            name="Normal",
            line=dict(color=color, width=1.5),
            opacity=0.6,
        ))
        if not anomalies.empty:
            band_col_map = anomalies["anomaly_band"].map(BAND_COLORS).fillna("#FF4444")
            fig.add_trace(go.Scatter(
                x=anomalies["date"],
                y=anomalies[y_col],
                mode="markers",
                name="Anomaly",
                marker=dict(
                    color=anomalies["anomaly_band"].map(BAND_COLORS).tolist(),
                    size=8,
                    symbol="diamond",
                    line=dict(color="#FFFFFF", width=1),
                ),
                text=anomalies["anomaly_label"],
                hovertemplate="<b>%{x}</b><br>Value: %{y:.2f}<br>Label: %{text}<extra></extra>",
            ))
        apply_chart_theme(fig, f"🔬 Anomalies — {label}", height=320)
        fig.update_layout(hovermode="x unified", yaxis_title=label)
        with col:
            st.plotly_chart(fig, use_container_width=True)


def _render_score_distribution(df: pd.DataFrame) -> None:
    """Histogram of anomaly scores."""
    if "anomaly_score" not in df.columns:
        return

    scores = df["anomaly_score"].dropna()
    thresh = scores.quantile(0.05)

    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=scores,
        nbinsx=50,
        marker_color=COLORS["info"],
        opacity=0.75,
        name="All Records",
    ))
    fig.add_vline(
        x=thresh,
        line_dash="dash",
        line_color=COLORS["danger"],
        annotation_text=f"Critical Threshold ({thresh:.3f})",
        annotation_position="top right",
        annotation_font_color=COLORS["danger"],
    )
    apply_chart_theme(fig, "Isolation Forest Score Distribution", height=320)
    fig.update_layout(
        xaxis_title="Anomaly Score (lower = more anomalous)",
        yaxis_title="Count",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_band_breakdown(bands: dict) -> None:
    """Donut chart of anomaly bands."""
    labels = [k for k in ["Critical", "Moderate", "Normal"] if k in bands]
    values = [bands[k] for k in labels]
    colours = [BAND_COLORS.get(k, "#555") for k in labels]

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.6,
        marker_colors=colours,
        textinfo="label+percent",
        textfont_size=12,
    )])
    apply_chart_theme(fig, "Anomaly Band Breakdown", height=320)
    st.plotly_chart(fig, use_container_width=True)


def _render_anomaly_table(anomaly_table: pd.DataFrame) -> None:
    display = anomaly_table.copy()

    # Format columns
    if "anomaly_score" in display.columns:
        display["anomaly_score"] = display["anomaly_score"].round(4)
    if "transfer_efficiency_pct" in display.columns:
        display["transfer_efficiency_pct"] = display["transfer_efficiency_pct"].round(2)
    if "discharge_effectiveness_pct" in display.columns:
        display["discharge_effectiveness_pct"] = display["discharge_effectiveness_pct"].round(2)
    if "date" in display.columns:
        display["date"] = display["date"].astype(str)

    rename_map = {
        "date":                          "Date",
        "anomaly_score":                 "Score ↓",
        "anomaly_band":                  "Band",
        "anomaly_label":                 "Label",
        "transfer_efficiency_pct":       "Transfer Eff. %",
        "discharge_effectiveness_pct":   "Discharge Eff. %",
        "daily_backlog":                 "Daily Backlog",
        "cbp_custody":                   "CBP Population",
        "hhs_care":                      "HHS Population",
    }
    display = display.rename(columns={k: v for k, v in rename_map.items() if k in display.columns})

    st.dataframe(display, use_container_width=True, hide_index=True)


def _render_monthly_anomaly_bar(df: pd.DataFrame) -> None:
    monthly = (
        df[df["is_anomaly"]]
        .groupby(df["date"].dt.to_period("M"))
        .agg(anomaly_count=("is_anomaly", "sum"))
        .reset_index()
    )
    monthly["month"] = monthly["date"].astype(str)

    if monthly.empty:
        st.info("No monthly anomaly data available.")
        return

    fig = go.Figure(go.Bar(
        x=monthly["month"],
        y=monthly["anomaly_count"],
        marker_color=COLORS["danger"],
        opacity=0.8,
        text=monthly["anomaly_count"],
        textposition="outside",
    ))
    apply_chart_theme(fig, "Monthly Anomaly Count", height=320)
    fig.update_layout(xaxis_tickangle=-45, yaxis_title="Anomaly Count")
    st.plotly_chart(fig, use_container_width=True)


def _render_feature_correlation(df: pd.DataFrame) -> None:
    """Bar chart of Pearson correlations between features and anomaly score."""
    if "anomaly_score" not in df.columns:
        return

    feature_cols = [
        "transfer_efficiency_pct", "discharge_effectiveness_pct",
        "throughput_rate_pct", "daily_backlog", "cbp_custody", "hhs_care",
    ]
    available = [c for c in feature_cols if c in df.columns]
    corrs = df[available + ["anomaly_score"]].corr()["anomaly_score"].drop("anomaly_score")

    fig = go.Figure(go.Bar(
        x=corrs.index.tolist(),
        y=corrs.values.tolist(),
        marker_color=[COLORS["danger"] if v < 0 else COLORS["success"] for v in corrs.values],
        text=[f"{v:.3f}" for v in corrs.values],
        textposition="outside",
    ))
    apply_chart_theme(fig, "Feature Correlation with Anomaly Score", height=320)
    fig.update_layout(
        yaxis_title="Pearson Correlation",
        xaxis_title="Feature",
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)
