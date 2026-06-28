"""
src/feature_engineering.py
--------------------------
Derives all KPI metrics and rolling statistics from the cleaned DataFrame.
All new columns are appended in-place and the enriched DataFrame returned.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Small epsilon to avoid division-by-zero
# ---------------------------------------------------------------------------
_EPS = 1e-9

# ---------------------------------------------------------------------------
# Rolling window sizes (days)
# ---------------------------------------------------------------------------
WINDOWS = [7, 14, 30]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute all derived features for the UAC pipeline.

    Input columns expected (from preprocessing.py):
        date, apprehended, cbp_custody, transferred, hhs_care, discharged

    New columns added
    -----------------
    transfer_efficiency      : transferred / cbp_custody  [0–1]
    discharge_effectiveness  : discharged  / hhs_care     [0–1]
    throughput_rate          : discharged  / apprehended  [0–1]
    daily_backlog            : apprehended - discharged
    cumulative_backlog       : cumsum(daily_backlog)
    outcome_stability        : 7-day rolling std of discharge_effectiveness
    *_ma7 / *_ma14 / *_ma30  : rolling moving averages
    transfer_efficiency_pct  : transfer_efficiency * 100
    discharge_effectiveness_pct : discharge_effectiveness * 100
    throughput_rate_pct      : throughput_rate * 100

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned DataFrame from preprocessing.preprocess().

    Returns
    -------
    pd.DataFrame
        Original DataFrame augmented with derived feature columns.
    """
    df = df.copy()

    # ------------------------------------------------------------------
    # 1. Core efficiency ratios  (clamped to [0, 1])
    # ------------------------------------------------------------------
    df["transfer_efficiency"] = np.clip(
        df["transferred"] / (df["cbp_custody"] + _EPS), 0, 1
    )
    df["discharge_effectiveness"] = np.clip(
        df["discharged"] / (df["hhs_care"] + _EPS), 0, 1
    )
    df["throughput_rate"] = np.clip(
        df["discharged"] / (df["apprehended"] + _EPS), 0, 1
    )

    # Percentage versions for display
    df["transfer_efficiency_pct"]      = df["transfer_efficiency"]     * 100
    df["discharge_effectiveness_pct"]  = df["discharge_effectiveness"] * 100
    df["throughput_rate_pct"]          = df["throughput_rate"]         * 100

    # ------------------------------------------------------------------
    # 2. Backlog metrics
    # ------------------------------------------------------------------
    df["daily_backlog"]      = df["apprehended"] - df["discharged"]
    df["cumulative_backlog"] = df["daily_backlog"].cumsum()

    # ------------------------------------------------------------------
    # 3. Outcome stability (7-day rolling std of discharge_effectiveness)
    # ------------------------------------------------------------------
    df["outcome_stability"] = (
        df["discharge_effectiveness"]
        .rolling(window=7, min_periods=1)
        .std()
        .fillna(0)
    )

    # ------------------------------------------------------------------
    # 4. Rolling moving averages for key operational series
    # ------------------------------------------------------------------
    roll_targets = {
        "transferred":             "transfers",
        "discharged":              "discharges",
        "daily_backlog":           "backlog",
        "transfer_efficiency_pct": "transfer_eff",
        "discharge_effectiveness_pct": "discharge_eff",
        "apprehended":             "apprehended",
    }

    for src_col, alias in roll_targets.items():
        for w in WINDOWS:
            col_name = f"{alias}_ma{w}"
            df[col_name] = (
                df[src_col]
                .rolling(window=w, min_periods=1)
                .mean()
            )

    # ------------------------------------------------------------------
    # 5. Month / Year helpers for grouping
    # ------------------------------------------------------------------
    df["year"]       = df["date"].dt.year
    df["month"]      = df["date"].dt.month
    df["month_name"] = df["date"].dt.strftime("%b %Y")
    df["week"]       = df["date"].dt.isocalendar().week.astype(int)

    logger.info(
        "Feature engineering complete: %d base rows, %d total columns.",
        len(df),
        len(df.columns),
    )
    return df


def get_feature_summary(df: pd.DataFrame) -> dict:
    """
    Return descriptive statistics for the engineered features.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from engineer_features().

    Returns
    -------
    dict
        Summary statistics keyed by metric name.
    """
    key_cols = [
        "transfer_efficiency_pct",
        "discharge_effectiveness_pct",
        "throughput_rate_pct",
        "daily_backlog",
        "cumulative_backlog",
        "outcome_stability",
    ]
    available = [c for c in key_cols if c in df.columns]
    return df[available].describe().to_dict()
