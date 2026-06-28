"""
dashboard/views/forecasting.py
-------------------------------
Page 6 — Forecasting (Prophet 30-Day Outlook)
Renders 4 forecast charts with confidence intervals, horizon slider,
trend decomposition, forecast summary table, and scenario cards.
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

from src.forecasting import run_forecasts, get_forecast_summary, FORECAST_TARGETS, DEFAULT_HORIZON
from src.utils import apply_chart_theme, fmt_number, COLORS

# Forecast display configuration
FORECAST_CONFIG = {
    "apprehended": {"label": "Daily Apprehensions",    "color": COLORS["apprehended"], "icon": "📥"},
    "transferred": {"label": "Daily CBP→HHS Transfers","color": COLORS["transfer"],    "icon": "🔄"},
    "hhs_care":    {"label": "HHS Population",          "color": COLORS["hhs"],        "icon": "🏥"},
    "discharged":  {"label": "Daily Discharges",        "color": COLORS["discharge"],  "icon": "🏠"},
}

TREND_ICONS = {"Rising": "📈", "Falling": "📉", "Stable": "➡️"}
TREND_COLORS = {
    "Rising":  {"apprehended": COLORS["danger"],  "transferred": COLORS["success"],
                "hhs_care":    COLORS["danger"],  "discharged":  COLORS["success"]},
    "Falling": {"apprehended": COLORS["success"], "transferred": COLORS["danger"],
                "hhs_care":    COLORS["success"], "discharged":  COLORS["danger"]},
    "Stable":  {k: COLORS["muted"] for k in FORECAST_CONFIG},
}


# ---------------------------------------------------------------------------
# Cached forecast runner
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner="📈  Running Prophet forecasts… (this may take 30–60 s)")
def get_forecasts_cached(df_key: str, _df: pd.DataFrame, horizon: int) -> dict:
    """Cache-wrapper around run_forecasts with horizon support."""
    return run_forecasts(_df, horizon=horizon)


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render(df: pd.DataFrame) -> None:
    st.markdown("""
    <div class="section-title">
        <h2>📈 Forecasting — Operational Outlook</h2>
    </div>
    <p style="color:#8B949E; margin-bottom:24px;">
        Prophet time-series forecasts for all four key UAC operational metrics with
        configurable horizon, 80% confidence intervals, and trend decomposition.
    </p>
    """, unsafe_allow_html=True)

    # ── Controls ───────────────────────────────────────────────────────────────
    ctrl_l, ctrl_m, ctrl_r = st.columns([1, 1, 2])
    with ctrl_l:
        horizon = st.slider(
            "Forecast Horizon (days)", min_value=7, max_value=90,
            value=DEFAULT_HORIZON, step=7, key="fc_horizon",
        )
    with ctrl_m:
        show_ci   = st.toggle("Confidence Intervals", value=True, key="fc_ci")
        show_hist = st.toggle("Show History",         value=True, key="fc_hist")
        show_trend = st.toggle("Show Trend Line",     value=False, key="fc_trend")

    # ── Run forecasts ──────────────────────────────────────────────────────────
    df_key    = f"{df['date'].min()}_{df['date'].max()}_{len(df)}_{horizon}"
    forecasts = get_forecasts_cached(df_key, df, horizon)

    if not forecasts:
        st.error(
            "Prophet forecasting is unavailable. "
            "Ensure `prophet` is installed: `pip install prophet`",
            icon="⚠️",
        )
        return

    fc_summary = get_forecast_summary(forecasts)

    # ── Forecast metric summary cards ──────────────────────────────────────────
    _render_forecast_summary_cards(fc_summary)

    # ── 4 Forecast charts (2×2 grid) ──────────────────────────────────────────
    st.markdown("#### 📊 Forecast Charts")
    metrics = list(FORECAST_CONFIG.keys())

    for row_start in range(0, len(metrics), 2):
        cols = st.columns(2)
        for col_idx, col in enumerate(cols):
            metric_idx = row_start + col_idx
            if metric_idx >= len(metrics):
                break

            metric = metrics[metric_idx]
            cfg    = FORECAST_CONFIG[metric]

            if metric not in forecasts:
                with col:
                    st.warning(f"Forecast unavailable for {cfg['label']}.")
                continue

            fc   = forecasts[metric]
            hist = fc[fc["actual"].notna()]
            fut  = fc[fc["actual"].isna()]

            fig = _build_forecast_chart(
                fc, hist, fut, cfg, metric, fc_summary,
                show_ci, show_hist, show_trend,
            )

            with col:
                st.plotly_chart(fig, use_container_width=True)
                _render_metric_peek(fut, cfg, fc_summary.get(metric, {}))

    # ── Forecast Summary Table ─────────────────────────────────────────────────
    st.markdown("#### 📋 30-Day Forecast Summary Table")
    _render_forecast_table(forecasts, fc_summary)

    # ── Interpretation Notes ───────────────────────────────────────────────────
    with st.expander("📖 Model Notes & Interpretation Guide", expanded=False):
        st.markdown("""
        **Model:** Meta Prophet with the following configuration:
        - Weekly + yearly seasonality enabled
        - `changepoint_prior_scale = 0.15` (moderate flexibility)
        - `seasonality_prior_scale = 12.0`
        - 80% prediction interval (`interval_width = 0.80`)
        - Forecasts clipped to non-negative values

        **Confidence Intervals:**
        Shaded regions represent 80% prediction intervals. There is an 80% probability
        that the true value falls within this band.

        **Trend Direction:**
        - 📈 Rising = forecast end value >2% above start
        - 📉 Falling = forecast end value <2% below start
        - ➡️ Stable = within ±2% range

        **Key Limitations:**
        - Forecasts assume continuation of current patterns
        - Policy changes, emergencies, or geopolitical events are not modelled
        - Accuracy degrades beyond 30 days

        **Seasonality:**
        The UAC program typically experiences a spring surge (March–June) and
        relative calm in Q3. The model learns these patterns from historical data.
        """)


# ---------------------------------------------------------------------------
# Sub-render helpers
# ---------------------------------------------------------------------------

def _build_forecast_chart(
    fc, hist, fut, cfg, metric, fc_summary,
    show_ci: bool, show_hist: bool, show_trend: bool,
) -> go.Figure:
    fig = go.Figure()
    color = cfg["color"]

    # Historical actuals
    if show_hist and not hist.empty:
        # Downsample for readability (show last 180 days of history)
        hist_display = hist.tail(180)
        fig.add_trace(go.Scatter(
            x=hist_display["ds"], y=hist_display["actual"],
            name="Historical",
            mode="lines",
            line=dict(color=color, width=1.5),
            opacity=0.65,
        ))

    # Confidence band
    if show_ci and not fut.empty:
        fig.add_trace(go.Scatter(
            x=pd.concat([fut["ds"], fut["ds"][::-1]]),
            y=pd.concat([fut["yhat_upper"], fut["yhat_lower"][::-1]]),
            fill="toself",
            fillcolor=f"rgba({_hex_rgb(color)},0.15)",
            line_color="rgba(0,0,0,0)",
            name="80% CI",
            showlegend=True,
        ))

    # Forecast line
    if not fut.empty:
        fig.add_trace(go.Scatter(
            x=fut["ds"], y=fut["yhat"],
            name="Forecast",
            mode="lines",
            line=dict(color=color, width=2.5, dash="dot"),
        ))

    # Trend line
    if show_trend and "trend" in fc.columns and not hist.empty:
        trend_display = fc.tail(len(hist.tail(180)) + len(fut))
        fig.add_trace(go.Scatter(
            x=trend_display["ds"], y=trend_display["trend"],
            name="Trend",
            mode="lines",
            line=dict(color=COLORS["muted"], width=1, dash="longdash"),
            opacity=0.5,
        ))

    # Forecast start line
    if not hist.empty and not fut.empty:
        fig.add_vline(
            x=hist["ds"].max().timestamp() * 1000,
            line_dash="dash",
            line_color=COLORS["muted"],
            line_width=1,
            annotation_text="Forecast Start",
            annotation_position="top left",
            annotation_font_color=COLORS["muted"],
        )

    apply_chart_theme(fig, f"{cfg['icon']} {cfg['label']}", height=360)
    fig.update_layout(
        yaxis_title="Count",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=-0.25),
    )
    return fig


def _render_metric_peek(fut: pd.DataFrame, cfg: dict, summary: dict) -> None:
    if fut.empty or not summary:
        return
    direction  = summary.get("trend_direction", "Stable")
    trend_icon = TREND_ICONS.get(direction, "➡️")
    peak_v     = summary.get("max_predicted", 0)
    final_v    = summary.get("final_yhat", 0)
    final_lo   = summary.get("final_lower", 0)
    final_hi   = summary.get("final_upper", 0)
    color      = cfg["color"]

    st.markdown(
        f"""<div style="background:rgba(255,255,255,0.02); border:1px solid #21262D;
                        border-radius:8px; padding:10px 14px; margin-top:-8px;
                        font-size:12px; color:#8B949E; display:flex;
                        justify-content:space-between; align-items:center;">
            <span>Trend: <b style="color:{color};">{trend_icon} {direction}</b></span>
            <span>Peak: <b style="color:{color};">{fmt_number(peak_v)}</b></span>
            <span>Day {len(fut)}: <b style="color:{color};">{fmt_number(final_v)}</b>
                <span style="color:#555;">[{fmt_number(final_lo)}–{fmt_number(final_hi)}]</span>
            </span>
        </div>""",
        unsafe_allow_html=True,
    )


def _render_forecast_summary_cards(fc_summary: dict) -> None:
    cols = st.columns(len(FORECAST_CONFIG))
    for col, (metric, cfg) in zip(cols, FORECAST_CONFIG.items()):
        s = fc_summary.get(metric, {})
        direction  = s.get("trend_direction", "—")
        trend_icon = TREND_ICONS.get(direction, "➡️")
        final      = s.get("final_yhat", 0)
        with col:
            st.markdown(f"""
            <div style="background:rgba(255,255,255,0.02); border:1px solid #21262D;
                         border-top:3px solid {cfg['color']}; border-radius:10px;
                         padding:14px; text-align:center;">
                <div style="font-size:18px; margin-bottom:4px;">{cfg['icon']}</div>
                <div style="font-size:11px; color:#8B949E;">{cfg['label']}</div>
                <div style="font-size:22px; font-weight:800; color:{cfg['color']};
                             margin-top:6px;">{fmt_number(final)}</div>
                <div style="font-size:12px; color:#8B949E; margin-top:4px;">
                    {trend_icon} <b>{direction}</b>
                </div>
            </div>
            """, unsafe_allow_html=True)


def _render_forecast_table(forecasts: dict, fc_summary: dict) -> None:
    rows = []
    for metric, cfg in FORECAST_CONFIG.items():
        if metric not in forecasts:
            continue
        s = fc_summary.get(metric, {})
        rows.append({
            "Metric":         cfg["label"],
            "Trend":          f"{TREND_ICONS.get(s.get('trend_direction','—'),'—')} {s.get('trend_direction','—')}",
            "Peak Forecast":  fmt_number(s.get("max_predicted", 0)),
            "Min Forecast":   fmt_number(s.get("min_predicted", 0)),
            "Day-End Value":  fmt_number(s.get("final_yhat",    0)),
            "Lower 80% CI":   fmt_number(s.get("final_lower",   0)),
            "Upper 80% CI":   fmt_number(s.get("final_upper",   0)),
        })
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def _hex_rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    return f"{int(h[0:2],16)},{int(h[2:4],16)},{int(h[4:6],16)}"
