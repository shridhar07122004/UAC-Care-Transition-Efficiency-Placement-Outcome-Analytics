"""
src/utils.py
------------
Shared utility functions, chart theme configuration, and color palettes
used throughout the UAC analytics platform.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import plotly.io as pio

# ---------------------------------------------------------------------------
# Color palette (Dynamic Modern Dark - Purple & Cyan)
# ---------------------------------------------------------------------------
COLORS = {
    "primary":       "#00F5D4",   # Neon Cyan
    "secondary":     "#9D4EDD",   # Electric Purple
    "accent":        "#F15BB5",   # Vibrant Pink
    "success":       "#00F5D4",   # Cyan (Good)
    "warning":       "#FEE440",   # Neon Yellow
    "danger":        "#F15BB5",   # Pink (Bad)
    "info":          "#9B5DE5",   # Purple Info
    "muted":         "#4A4E69",   # Muted Blue Grey
    "bg_dark":       "#0A0914",   # Deep Purple-Black background
    "bg_card":       "rgba(26, 22, 49, 0.6)",   # Glassy Card background
    "bg_plot":       "rgba(0, 0, 0, 0)",   # Transparent Plot background
    "grid":          "rgba(255, 255, 255, 0.05)",   # Subtle Grid lines
    "text_primary":  "#F8F9FA",   # Bright Text
    "text_secondary":"#ADB5BD",   # Dimmed Text
    "transfer":      "#00F5D4",
    "discharge":     "#9D4EDD",
    "apprehended":   "#F15BB5",
    "hhs":           "#FEE440",
    "backlog":       "#FF9F1C",
    "anomaly":       "#F15BB5",
}

SEVERITY_COLORS = {
    "High":   COLORS["danger"],
    "Medium": COLORS["warning"],
    "Low":    COLORS["info"],
}

RISK_COLORS = {
    "Critical": COLORS["danger"],
    "High":     "#FF7043",
    "Medium":   COLORS["warning"],
    "Low":      COLORS["success"],
}

# ---------------------------------------------------------------------------
# Plotly dark theme
# ---------------------------------------------------------------------------
PLOTLY_TEMPLATE = "plotly_dark"

CHART_LAYOUT_DEFAULTS: dict[str, Any] = {
    "template":         PLOTLY_TEMPLATE,
    "paper_bgcolor":    COLORS["bg_dark"],
    "plot_bgcolor":     COLORS["bg_plot"],
    "font":             {"family": "Inter, Arial, sans-serif", "color": COLORS["text_primary"], "size": 13},
    "xaxis":            {"gridcolor": COLORS["grid"], "zeroline": False, "showgrid": True},
    "yaxis":            {"gridcolor": COLORS["grid"], "zeroline": False, "showgrid": True},
    "margin":           {"l": 60, "r": 30, "t": 60, "b": 60},
    "legend":           {"bgcolor": "rgba(0,0,0,0)", "font": {"size": 12}},
    "hoverlabel":       {"bgcolor": COLORS["bg_card"], "font_size": 13},
}


def apply_chart_theme(fig: go.Figure, title: str = "", height: int = 420) -> go.Figure:
    """
    Apply the standard dark theme to any Plotly figure.

    Parameters
    ----------
    fig : go.Figure
    title : str
    height : int

    Returns
    -------
    go.Figure
    """
    layout = {**CHART_LAYOUT_DEFAULTS, "height": height}
    if title:
        layout["title"] = {
            "text":    title,
            "font":    {"size": 16, "color": COLORS["text_primary"]},
            "x":       0.02,
            "xanchor":"left",
        }
    fig.update_layout(**layout)
    return fig


# ---------------------------------------------------------------------------
# Number formatting helpers
# ---------------------------------------------------------------------------

def fmt_number(value: float | int, decimals: int = 0) -> str:
    """Format large numbers with comma separators."""
    if decimals:
        return f"{value:,.{decimals}f}"
    return f"{int(value):,}"


def fmt_pct(value: float, decimals: int = 1) -> str:
    """Format a percentage value."""
    return f"{value:.{decimals}f}%"


def delta_arrow(delta: float) -> str:
    """Return an arrow string based on the sign of a delta."""
    if delta > 0:
        return "▲"
    if delta < 0:
        return "▼"
    return "—"


def delta_color(delta: float, positive_is_good: bool = True) -> str:
    """Return a CSS-compatible color for a delta value."""
    if delta == 0:
        return COLORS["muted"]
    good = (delta > 0) == positive_is_good
    return COLORS["success"] if good else COLORS["danger"]


# ---------------------------------------------------------------------------
# Date utilities
# ---------------------------------------------------------------------------

def date_range_label(df) -> str:
    """Return a human-readable date range label for a DataFrame."""
    start = df["date"].min().strftime("%b %d, %Y")
    end   = df["date"].max().strftime("%b %d, %Y")
    return f"{start} — {end}"
