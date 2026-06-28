"""
src/kpi_engine.py
-----------------
Computes aggregate KPI statistics from the enriched DataFrame.
Returns a structured dict consumed by the dashboard overview page.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def compute_kpis(df: pd.DataFrame) -> dict:
    """
    Calculate all executive-level KPIs.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from feature_engineering.engineer_features().

    Returns
    -------
    dict
        Dictionary with KPI values, formatted strings, and trend indicators.
    """
    total_apprehended = int(df["apprehended"].sum())
    total_transferred = int(df["transferred"].sum())
    total_discharged  = int(df["discharged"].sum())

    avg_transfer_eff  = float(df["transfer_efficiency_pct"].mean())
    avg_discharge_eff = float(df["discharge_effectiveness_pct"].mean())
    avg_throughput    = float(df["throughput_rate_pct"].mean())

    current_backlog   = int(df["cumulative_backlog"].iloc[-1])
    avg_daily_backlog = float(df["daily_backlog"].mean())
    max_daily_backlog = int(df["daily_backlog"].max())

    avg_cbp_pop  = float(df["cbp_custody"].mean())
    avg_hhs_pop  = float(df["hhs_care"].mean())
    peak_cbp_pop = int(df["cbp_custody"].max())
    peak_hhs_pop = int(df["hhs_care"].max())

    # --- 30-day trend deltas ---
    if len(df) >= 30:
        recent   = df.tail(30)
        previous = df.iloc[-60:-30] if len(df) >= 60 else df.head(30)

        transfer_eff_delta  = recent["transfer_efficiency_pct"].mean()  - previous["transfer_efficiency_pct"].mean()
        discharge_eff_delta = recent["discharge_effectiveness_pct"].mean() - previous["discharge_effectiveness_pct"].mean()
        throughput_delta    = recent["throughput_rate_pct"].mean() - previous["throughput_rate_pct"].mean()
        backlog_delta       = recent["daily_backlog"].mean() - previous["daily_backlog"].mean()
    else:
        transfer_eff_delta = discharge_eff_delta = throughput_delta = backlog_delta = 0.0

    kpis = {
        # ---- Volume KPIs ----
        "total_apprehended":      total_apprehended,
        "total_transferred":      total_transferred,
        "total_discharged":       total_discharged,

        # ---- Efficiency KPIs ----
        "avg_transfer_efficiency":      round(avg_transfer_eff,  1),
        "avg_discharge_effectiveness":  round(avg_discharge_eff, 1),
        "avg_throughput_rate":          round(avg_throughput,    1),

        # ---- Backlog KPIs ----
        "current_backlog":   current_backlog,
        "avg_daily_backlog": round(avg_daily_backlog, 1),
        "max_daily_backlog": max_daily_backlog,

        # ---- Population KPIs ----
        "avg_cbp_population":  round(avg_cbp_pop,  0),
        "avg_hhs_population":  round(avg_hhs_pop,  0),
        "peak_cbp_population": peak_cbp_pop,
        "peak_hhs_population": peak_hhs_pop,

        # ---- 30-day Trend Deltas ----
        "transfer_eff_delta":  round(transfer_eff_delta,  1),
        "discharge_eff_delta": round(discharge_eff_delta, 1),
        "throughput_delta":    round(throughput_delta,    1),
        "backlog_delta":       round(backlog_delta,       1),
    }

    logger.info("KPIs computed. Transfer Eff: %.1f%%, Discharge Eff: %.1f%%",
                avg_transfer_eff, avg_discharge_eff)
    return kpis


def compute_monthly_kpis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate KPIs by calendar month.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame.

    Returns
    -------
    pd.DataFrame
        Monthly aggregated KPI DataFrame.
    """
    monthly = (
        df.groupby(["year", "month"])
        .agg(
            total_apprehended      = ("apprehended",              "sum"),
            total_transferred      = ("transferred",              "sum"),
            total_discharged       = ("discharged",               "sum"),
            avg_cbp_custody        = ("cbp_custody",              "mean"),
            avg_hhs_care           = ("hhs_care",                 "mean"),
            avg_transfer_eff       = ("transfer_efficiency_pct",  "mean"),
            avg_discharge_eff      = ("discharge_effectiveness_pct", "mean"),
            avg_throughput         = ("throughput_rate_pct",      "mean"),
            total_backlog          = ("daily_backlog",            "sum"),
        )
        .reset_index()
    )

    # Month label for display
    monthly["period"] = pd.to_datetime(
        monthly[["year", "month"]].assign(day=1)
    ).dt.strftime("%b %Y")

    return monthly
