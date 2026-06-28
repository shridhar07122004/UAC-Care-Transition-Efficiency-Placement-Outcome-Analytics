"""
src/bottleneck_detector.py
--------------------------
Phase 4 — Rule-Based Bottleneck Detection Engine
=================================================
Evaluates six operational rules against the enriched UAC DataFrame
and returns structured alert records with severity, trend context,
and deduplication support.

Rules
-----
1.  Transfer Efficiency < 50 %           → Transfer Bottleneck       (High)
2.  Discharge Effectiveness < 5 %        → Placement Bottleneck      (High)
3.  Backlog rising for 7 consecutive days → Accumulation Risk        (Medium)
4.  Throughput > 15 % below 30-day avg   → Pipeline Slowdown        (Low)
5.  CBP Population > 80 % of peak        → CBP Capacity Pressure    (Medium)
6.  HHS Population > 85 % of peak        → HHS Surge Risk           (High)
"""

from __future__ import annotations

import logging
from typing import List, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configurable thresholds
# ---------------------------------------------------------------------------
TRANSFER_EFF_THRESHOLD    = 50.0   # %
DISCHARGE_EFF_THRESHOLD   = 5.0    # % (real dataset range is 0–7 %)
BACKLOG_RISING_DAYS       = 7      # consecutive rising days
THROUGHPUT_LOOKBACK_DAYS  = 30
THROUGHPUT_DROP_PCT       = 0.15   # >15% below rolling avg triggers alert
CBP_CAPACITY_PCT          = 0.80   # 80% of historical peak = pressure
HHS_SURGE_PCT             = 0.85   # 85% of historical peak = surge risk

# Severity labels
SEV_HIGH   = "High"
SEV_MEDIUM = "Medium"
SEV_LOW    = "Low"

# Rule names
RULE_TRANSFER    = "Transfer Bottleneck"
RULE_PLACEMENT   = "Placement Bottleneck"
RULE_ACCUMULATE  = "Accumulation Risk"
RULE_SLOWDOWN    = "Pipeline Slowdown"
RULE_CBP_CAP     = "CBP Capacity Pressure"
RULE_HHS_SURGE   = "HHS Surge Risk"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_bottlenecks(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """
    Run all six detection rules and return a unified, date-sorted alert list.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from feature_engineering.engineer_features().

    Returns
    -------
    List[dict]
        Each record contains:
        {date, issue, severity, metric, value, threshold, detail, rule_id}
    """
    alerts: List[Dict[str, Any]] = []

    alerts.extend(_rule_transfer_bottleneck(df))
    alerts.extend(_rule_placement_bottleneck(df))
    alerts.extend(_rule_backlog_accumulation(df))
    alerts.extend(_rule_pipeline_slowdown(df))
    alerts.extend(_rule_cbp_capacity(df))
    alerts.extend(_rule_hhs_surge(df))

    alerts.sort(key=lambda x: x["date"])
    logger.info("Bottleneck detection complete: %d total alerts.", len(alerts))
    return alerts


def get_active_alerts(df: pd.DataFrame, lookback_days: int = 30) -> List[Dict[str, Any]]:
    """
    Return deduplicated alerts from the most recent *lookback_days*.

    Deduplication: only the most-recent instance of each (rule, metric) pair
    is kept so the UI is not flooded with repetitive alerts.

    Parameters
    ----------
    df : pd.DataFrame
    lookback_days : int

    Returns
    -------
    List[dict]
        Recent, deduplicated alerts sorted High → Medium → Low.
    """
    all_alerts = detect_bottlenecks(df)
    cutoff     = df["date"].max() - pd.Timedelta(days=lookback_days)
    recent     = [a for a in all_alerts if pd.Timestamp(a["date"]) >= cutoff]

    # Deduplicate: keep highest-value instance per (issue, metric) pair
    seen: Dict[str, Dict] = {}
    for a in recent:
        key = f"{a['issue']}|{a['metric']}"
        if key not in seen or a["value"] > seen[key]["value"]:
            seen[key] = a
    recent = list(seen.values())

    sev_order = {SEV_HIGH: 0, SEV_MEDIUM: 1, SEV_LOW: 2}
    recent.sort(key=lambda x: sev_order.get(x["severity"], 3))
    return recent


def bottleneck_summary(alerts: List[Dict[str, Any]]) -> dict:
    """
    Summarise alert counts by severity, rule type, and date range.

    Parameters
    ----------
    alerts : List[dict]

    Returns
    -------
    dict
    """
    from collections import Counter
    return {
        "total":       len(alerts),
        "by_severity": dict(Counter(a["severity"] for a in alerts)),
        "by_issue":    dict(Counter(a["issue"]    for a in alerts)),
    }


def get_bottleneck_trend_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a daily summary DataFrame of active alert counts by severity
    for use in timeline charts.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Columns: date, High, Medium, Low, total
    """
    alerts = detect_bottlenecks(df)
    if not alerts:
        return pd.DataFrame(columns=["date", "High", "Medium", "Low", "total"])

    alert_df = pd.DataFrame(alerts)
    alert_df["date"] = pd.to_datetime(alert_df["date"])

    pivot = (
        alert_df.groupby(["date", "severity"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ["High", "Medium", "Low"]:
        if col not in pivot.columns:
            pivot[col] = 0
    pivot["total"] = pivot[["High", "Medium", "Low"]].sum(axis=1)
    return pivot


# ---------------------------------------------------------------------------
# Rule Implementations
# ---------------------------------------------------------------------------

def _rule_transfer_bottleneck(df: pd.DataFrame) -> List[dict]:
    """Rule 1 — Transfer Efficiency < 50 %."""
    alerts = []
    mask = df["transfer_efficiency_pct"] < TRANSFER_EFF_THRESHOLD
    for _, row in df[mask].iterrows():
        v = round(float(row["transfer_efficiency_pct"]), 1)
        alerts.append({
            "date":      row["date"].date(),
            "issue":     RULE_TRANSFER,
            "severity":  SEV_HIGH,
            "metric":    "Transfer Efficiency",
            "value":     v,
            "threshold": TRANSFER_EFF_THRESHOLD,
            "rule_id":   1,
            "detail":    (
                f"Transfer efficiency at {v:.1f}% is below the {TRANSFER_EFF_THRESHOLD}% target. "
                f"Children are remaining in CBP custody longer than operationally acceptable. "
                f"CBP population on this date: {int(row['cbp_custody']):,}."
            ),
        })
    return alerts


def _rule_placement_bottleneck(df: pd.DataFrame) -> List[dict]:
    """Rule 2 — Discharge Effectiveness < 5 % (calibrated to real data scale)."""
    alerts = []
    mask = df["discharge_effectiveness_pct"] < DISCHARGE_EFF_THRESHOLD
    for _, row in df[mask].iterrows():
        v = round(float(row["discharge_effectiveness_pct"]), 2)
        alerts.append({
            "date":      row["date"].date(),
            "issue":     RULE_PLACEMENT,
            "severity":  SEV_HIGH,
            "metric":    "Discharge Effectiveness",
            "value":     v,
            "threshold": DISCHARGE_EFF_THRESHOLD,
            "rule_id":   2,
            "detail":    (
                f"Discharge effectiveness at {v:.2f}% is critically low. "
                f"HHS Care population on this date: {int(row['hhs_care']):,}. "
                f"Only {int(row['discharged'])} children were discharged."
            ),
        })
    return alerts


def _rule_backlog_accumulation(df: pd.DataFrame) -> List[dict]:
    """Rule 3 — Daily backlog increasing for 7+ consecutive days."""
    alerts  = []
    backlog = df["daily_backlog"].values
    dates   = df["date"].values
    streak  = 0

    for i in range(1, len(backlog)):
        if backlog[i] > backlog[i - 1]:
            streak += 1
            if streak >= BACKLOG_RISING_DAYS:
                alerts.append({
                    "date":      pd.Timestamp(dates[i]).date(),
                    "issue":     RULE_ACCUMULATE,
                    "severity":  SEV_MEDIUM,
                    "metric":    "Daily Backlog",
                    "value":     int(backlog[i]),
                    "threshold": None,
                    "rule_id":   3,
                    "detail":    (
                        f"Daily backlog has risen for {streak} consecutive days "
                        f"(current value: {int(backlog[i]):+,}). "
                        "System inflow is consistently outpacing discharge capacity."
                    ),
                })
        else:
            streak = 0
    return alerts


def _rule_pipeline_slowdown(df: pd.DataFrame) -> List[dict]:
    """Rule 4 — Throughput > 15 % below 30-day rolling average."""
    alerts = []
    if len(df) < THROUGHPUT_LOOKBACK_DAYS * 2:
        return alerts

    throughput = df["throughput_rate_pct"].values
    dates      = df["date"].values

    for i in range(THROUGHPUT_LOOKBACK_DAYS, len(df)):
        window_avg = throughput[i - THROUGHPUT_LOOKBACK_DAYS:i].mean()
        current    = throughput[i]
        drop_threshold = window_avg * (1 - THROUGHPUT_DROP_PCT)

        if current < drop_threshold:
            alerts.append({
                "date":      pd.Timestamp(dates[i]).date(),
                "issue":     RULE_SLOWDOWN,
                "severity":  SEV_LOW,
                "metric":    "Throughput Rate",
                "value":     round(float(current), 1),
                "threshold": round(float(drop_threshold), 1),
                "rule_id":   4,
                "detail":    (
                    f"Throughput ({current:.1f}%) has dropped more than "
                    f"{int(THROUGHPUT_DROP_PCT * 100)}% below the "
                    f"{THROUGHPUT_LOOKBACK_DAYS}-day moving average "
                    f"({window_avg:.1f}%). Pipeline velocity is slowing."
                ),
            })
    return alerts


def _rule_cbp_capacity(df: pd.DataFrame) -> List[dict]:
    """Rule 5 — CBP population > 80 % of historical peak."""
    alerts   = []
    peak_cbp = df["cbp_custody"].max()
    if peak_cbp == 0:
        return alerts

    threshold = peak_cbp * CBP_CAPACITY_PCT
    mask      = df["cbp_custody"] > threshold

    for _, row in df[mask].iterrows():
        v = int(row["cbp_custody"])
        alerts.append({
            "date":      row["date"].date(),
            "issue":     RULE_CBP_CAP,
            "severity":  SEV_MEDIUM,
            "metric":    "CBP Custody Population",
            "value":     float(v),
            "threshold": float(round(threshold)),
            "rule_id":   5,
            "detail":    (
                f"CBP custody at {v:,} children ({100 * v / peak_cbp:.0f}% of peak). "
                f"Historical peak: {int(peak_cbp):,}. "
                "Immediate transfer surge capacity may be required."
            ),
        })
    return alerts


def _rule_hhs_surge(df: pd.DataFrame) -> List[dict]:
    """Rule 6 — HHS population > 85 % of historical peak."""
    alerts   = []
    peak_hhs = df["hhs_care"].max()
    if peak_hhs == 0:
        return alerts

    threshold = peak_hhs * HHS_SURGE_PCT
    mask      = df["hhs_care"] > threshold

    for _, row in df[mask].iterrows():
        v = int(row["hhs_care"])
        alerts.append({
            "date":      row["date"].date(),
            "issue":     RULE_HHS_SURGE,
            "severity":  SEV_HIGH,
            "metric":    "HHS Care Population",
            "value":     float(v),
            "threshold": float(round(threshold)),
            "rule_id":   6,
            "detail":    (
                f"HHS care population at {v:,} children ({100 * v / peak_hhs:.0f}% of peak). "
                f"Historical peak: {int(peak_hhs):,}. "
                "Shelter capacity may be critically constrained. "
                "Emergency overflow capacity activation recommended."
            ),
        })
    return alerts
