"""
dashboard/views/recommendations.py
------------------------------------
Page 7 — AI-Powered Recommendations
Renders risk gauge, prioritised recommendation cards,
KPI-to-action matrix, and operational insights summary.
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

from src.recommendation_engine import (
    generate_recommendations,
    get_overall_risk,
    get_risk_score,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_MEDIUM,
    RISK_LOW,
)
from src.utils import apply_chart_theme, fmt_number, COLORS, SEVERITY_COLORS

# Priority → colour mapping
PRIORITY_COLOURS = {
    1: "#FF4444",
    2: "#FF7043",
    3: "#FFB300",
    4: "#4FC3F7",
    5: "#66BB6A",
}

RISK_COLOURS = {
    RISK_CRITICAL: "#FF4444",
    RISK_HIGH:     "#FF7043",
    RISK_MEDIUM:   "#FFB300",
    RISK_LOW:      "#66BB6A",
}


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(df: pd.DataFrame, kpis: dict) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>💡 AI-Powered Recommendations</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Evidence-based, prioritised operational recommendations generated from current KPI values,
        detected bottlenecks, and historical trend analysis.
    </p>
    """, unsafe_allow_html=True)

    # ── Generate recommendations ───────────────────────────────────────────────
    recs        = generate_recommendations(df, kpis)
    overall_risk = get_overall_risk(kpis)
    risk_score   = get_risk_score(kpis)

    # ── Risk Gauge + Overview ──────────────────────────────────────────────────
    col_gauge, col_overview = st.columns([1, 2])

    with col_gauge:
        _render_risk_gauge(risk_score, overall_risk)

    with col_overview:
        _render_risk_overview(kpis, recs, overall_risk)

    # ── Filter controls ────────────────────────────────────────────────────────
    risk_filter = st.multiselect(
        "Filter by Risk Level",
        options=[RISK_CRITICAL, RISK_HIGH, RISK_MEDIUM, RISK_LOW],
        default=[RISK_CRITICAL, RISK_HIGH, RISK_MEDIUM, RISK_LOW],
        key="rec_risk_filter",
    )
    cat_filter = st.multiselect(
        "Filter by Category",
        options=sorted(set(r["category"] for r in recs)),
        default=sorted(set(r["category"] for r in recs)),
        key="rec_cat_filter",
    )

    filtered_recs = [
        r for r in recs
        if r["risk_level"] in risk_filter and r["category"] in cat_filter
    ]

    st.markdown(f"#### 📋 Recommendations ({len(filtered_recs)} of {len(recs)} shown)")

    # ── Recommendation Cards ───────────────────────────────────────────────────
    if not filtered_recs:
        st.success("✅ No recommendations match the selected filters.")
    else:
        for rec in filtered_recs:
            _render_recommendation_card(rec)

    # ── KPI vs Target Matrix ───────────────────────────────────────────────────
    st.markdown("#### 📊 KPI vs Target Matrix")
    _render_kpi_matrix(kpis)

    # ── Action Priority Heatmap ────────────────────────────────────────────────
    if len(recs) > 1:
        st.markdown("#### 🎯 Priority × Category Matrix")
        _render_priority_heatmap(recs)


# ---------------------------------------------------------------------------
# Sub-render helpers
# ---------------------------------------------------------------------------

def _render_risk_gauge(score: int, overall_risk: str) -> None:
    color = RISK_COLOURS.get(overall_risk, "#8B949E")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"suffix": " / 100", "font": {"color": color, "size": 28}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#8B949E"},
            "bar":  {"color": color, "thickness": 0.25},
            "bgcolor": "#161B22",
            "bordercolor": "#21262D",
            "steps": [
                {"range": [0, 25],  "color": "#1a2a1a"},
                {"range": [25, 50], "color": "#2a2a1a"},
                {"range": [50, 75], "color": "#2a1a1a"},
                {"range": [75, 100], "color": "#3a1a1a"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75,
                "value": score,
            },
        },
        title={
            "text": f"<b>Operational Risk</b><br><span style='color:{color};font-size:18px;'>{overall_risk}</span>",
            "font": {"color": "#E6EDF3", "size": 15},
        },
    ))
    fig.update_layout(
        paper_bgcolor="#0D1117",
        plot_bgcolor="#0D1117",
        height=280,
        margin=dict(t=60, b=20, l=30, r=30),
    )
    st.plotly_chart(fig, use_container_width=True)


def _render_risk_overview(kpis: dict, recs: list, overall_risk: str) -> None:
    color = RISK_COLOURS.get(overall_risk, "#8B949E")

    critical_count = sum(1 for r in recs if r["risk_level"] == RISK_CRITICAL)
    high_count     = sum(1 for r in recs if r["risk_level"] == RISK_HIGH)
    medium_count   = sum(1 for r in recs if r["risk_level"] == RISK_MEDIUM)

    te = kpis.get("avg_transfer_efficiency",    0)
    de = kpis.get("avg_discharge_effectiveness", 0)
    tp = kpis.get("avg_throughput_rate",        0)

    st.markdown(f"""
    <div style="background:rgba(255,255,255,0.02); border:1px solid {color}44;
                border-left:4px solid {color}; border-radius:12px; padding:20px;">
        <div style="font-size:13px; color:#8B949E; margin-bottom:14px;
                     text-transform:uppercase; letter-spacing:1px;">System Status Overview</div>
        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:16px; margin-bottom:16px;">
            <div style="text-align:center;">
                <div style="font-size:32px; font-weight:800; color:{RISK_COLOURS[RISK_CRITICAL]};">{critical_count}</div>
                <div style="font-size:11px; color:#8B949E;">Critical Recs</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:32px; font-weight:800; color:{RISK_COLOURS[RISK_HIGH]};">{high_count}</div>
                <div style="font-size:11px; color:#8B949E;">High Priority</div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:32px; font-weight:800; color:{RISK_COLOURS[RISK_MEDIUM]};">{medium_count}</div>
                <div style="font-size:11px; color:#8B949E;">Medium Priority</div>
            </div>
        </div>
        <div style="display:grid; grid-template-columns:1fr 1fr 1fr; gap:12px;">
            <div style="background:#161B22; border-radius:8px; padding:10px; text-align:center;">
                <div style="font-size:11px; color:#8B949E;">Transfer Eff.</div>
                <div style="font-size:18px; font-weight:700;
                             color:{'#66BB6A' if te>=50 else '#FF4444'};">{te:.1f}%</div>
            </div>
            <div style="background:#161B22; border-radius:8px; padding:10px; text-align:center;">
                <div style="font-size:11px; color:#8B949E;">Discharge Eff.</div>
                <div style="font-size:18px; font-weight:700;
                             color:{'#66BB6A' if de>=3.5 else '#FF4444'};">{de:.2f}%</div>
            </div>
            <div style="background:#161B22; border-radius:8px; padding:10px; text-align:center;">
                <div style="font-size:11px; color:#8B949E;">Throughput</div>
                <div style="font-size:18px; font-weight:700;
                             color:{'#66BB6A' if tp>=70 else '#FF4444'};">{tp:.1f}%</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


def _render_recommendation_card(rec: dict) -> None:
    priority = rec["priority"]
    color    = PRIORITY_COLOURS.get(priority, "#8B949E")
    risk_col = RISK_COLOURS.get(rec["risk_level"], "#8B949E")

    # Format action as numbered HTML list
    action_html = "<ol style='margin:6px 0 0 16px; padding:0; color:#C9D1D9; font-size:13px;'>"
    for line in rec["action"].strip().split("\n"):
        stripped = line.strip().lstrip("0123456789. ")
        if stripped:
            action_html += f"<li style='margin-bottom:4px;'>{stripped}</li>"
    action_html += "</ol>"

    metric_pct = ""
    if rec.get("metric_target") and rec.get("metric_target") != 0:
        gap = rec["metric_value"] - rec["metric_target"]
        metric_pct = f" ({gap:+.1f} vs target)"

    with st.expander(
        f"{rec['icon']} **[P{priority}]** {rec['title']}", expanded=(priority == 1)
    ):
        st.markdown(f"""
        <div style="padding:4px 0;">
            <div style="display:flex; gap:10px; align-items:center; margin-bottom:12px; flex-wrap:wrap;">
                <span style="background:{risk_col}22; color:{risk_col}; border:1px solid {risk_col}44;
                              border-radius:20px; padding:3px 12px; font-size:12px; font-weight:700;">
                    {rec['risk_level']}
                </span>
                <span style="background:#161B22; color:#8B949E; border:1px solid #21262D;
                              border-radius:20px; padding:3px 12px; font-size:12px;">
                    {rec['category']}
                </span>
                <span style="background:#161B22; color:#8B949E; border:1px solid #21262D;
                              border-radius:20px; padding:3px 12px; font-size:12px;">
                    📊 {rec['metric']}: <b style="color:#E6EDF3;">{rec['metric_value']:.2f}</b>
                    {metric_pct}
                </span>
            </div>
            <div style="color:#C9D1D9; font-size:14px; line-height:1.7; margin-bottom:14px;">
                {rec['description'].replace("**", "<b>").replace("**", "</b>")}
            </div>
            <div style="color:#8B949E; font-size:12px; text-transform:uppercase;
                         letter-spacing:1px; margin-bottom:6px; margin-top:10px;">
                Recommended Actions
            </div>
            {action_html}
        </div>
        """, unsafe_allow_html=True)


def _render_kpi_matrix(kpis: dict) -> None:
    targets = {
        "Transfer Efficiency":     (kpis.get("avg_transfer_efficiency",    0), 50.0,  "%"),
        "Discharge Effectiveness": (kpis.get("avg_discharge_effectiveness", 0), 3.5,  "%"),
        "Throughput Rate":         (kpis.get("avg_throughput_rate",        0), 70.0,  "%"),
        "Avg CBP Population":      (kpis.get("avg_cbp_population",         0), 200.0, ""),
        "Avg HHS Population":      (kpis.get("avg_hhs_population",         0), 8000.0, ""),
    }

    rows = []
    for label, (current, target, unit) in targets.items():
        gap = current - target
        if label in ("Avg CBP Population", "Avg HHS Population"):
            status = "✅ On Target" if current < target else "⚠️ Above Target"
            pct = min(100, int(100 * current / max(1, target)))
        else:
            status = "✅ On Target" if current >= target else "🚨 Below Target"
            pct = min(100, int(100 * current / max(0.001, target)))
        rows.append({
            "KPI":       label,
            "Current":   f"{current:.1f}{unit}",
            "Target":    f"{target:.1f}{unit}",
            "Gap":       f"{gap:+.1f}{unit}",
            "% of Target": f"{pct}%",
            "Status":    status,
        })

    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _render_priority_heatmap(recs: list) -> None:
    import pandas as pd
    rec_df = pd.DataFrame(recs)
    if rec_df.empty:
        return

    counts = (
        rec_df.groupby(["category", "risk_level"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )

    risk_levels = [RISK_CRITICAL, RISK_HIGH, RISK_MEDIUM, RISK_LOW]
    categories  = counts["category"].tolist()

    z_values = []
    for rl in risk_levels:
        if rl in counts.columns:
            z_values.append(counts[rl].tolist())
        else:
            z_values.append([0] * len(categories))

    fig = go.Figure(data=go.Heatmap(
        z=z_values,
        x=categories,
        y=risk_levels,
        colorscale=[[0, "#161B22"], [0.5, "#FF7100"], [1.0, "#FF4444"]],
        showscale=True,
        colorbar=dict(title="Count"),
        text=[[str(v) for v in row] for row in z_values],
        texttemplate="%{text}",
        textfont={"size": 14, "color": "#E6EDF3"},
        hovertemplate="Category: %{x}<br>Risk: %{y}<br>Count: %{z}<extra></extra>",
    ))
    apply_chart_theme(fig, "", height=280)
    fig.update_layout(xaxis_tickangle=-20)
    st.plotly_chart(fig, use_container_width=True)
