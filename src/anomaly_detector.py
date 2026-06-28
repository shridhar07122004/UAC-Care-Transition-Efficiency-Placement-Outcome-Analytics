"""
src/anomaly_detector.py
-----------------------
Phase 5 — Anomaly Detection using Isolation Forest
====================================================
Detects statistically unusual operational events in the UAC pipeline
using an ensemble of Isolation Forest models.

Features used
-------------
- transfer_efficiency_pct     : CBP → HHS flow efficiency
- discharge_effectiveness_pct : HHS → Sponsor placement rate
- throughput_rate_pct         : End-to-end pipeline speed
- daily_backlog               : Net daily accumulation (apprehended − discharged)
- cbp_custody                 : CBP population stock
- hhs_care                    : HHS population stock

Output
------
Adds two columns to the DataFrame:
  anomaly_score : float  (more negative = more anomalous; Isolation Forest convention)
  is_anomaly    : bool   (True = flagged as anomaly)
  anomaly_label : str    (human-readable explanation of anomaly type)
  anomaly_band  : str    ("Critical" | "Moderate" | "Normal")
"""

from __future__ import annotations

import logging
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
ANOMALY_CONTAMINATION = 0.05    # Expected proportion of anomalies (5 %)
N_ESTIMATORS          = 300     # More trees = more stable scores
RANDOM_STATE          = 42

# Feature groups for contextual anomaly labelling
FEATURES_EFFICIENCY = ["transfer_efficiency_pct", "discharge_effectiveness_pct", "throughput_rate_pct"]
FEATURES_VOLUME     = ["daily_backlog", "cbp_custody", "hhs_care"]
FEATURES_ALL        = FEATURES_EFFICIENCY + FEATURES_VOLUME


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def detect_anomalies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run Isolation Forest anomaly detection on the enriched UAC DataFrame.

    Uses RobustScaler (median/IQR) instead of StandardScaler to reduce
    sensitivity to the extreme values already present in the dataset.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from feature_engineering.engineer_features().

    Returns
    -------
    pd.DataFrame
        Input DataFrame with four additional columns:
        anomaly_score, is_anomaly, anomaly_label, anomaly_band
    """
    df = df.copy()

    # Initialise columns
    df["anomaly_score"] = 0.0
    df["is_anomaly"]    = False
    df["anomaly_label"] = "Normal"
    df["anomaly_band"]  = "Normal"

    available = [f for f in FEATURES_ALL if f in df.columns]
    if len(available) < 2:
        logger.warning("Insufficient features for anomaly detection.")
        return df

    feature_df = df[available].copy()
    valid_mask = feature_df.notna().all(axis=1)

    if valid_mask.sum() < 20:
        logger.warning("Too few valid rows (%d) for anomaly detection.", valid_mask.sum())
        return df

    X = feature_df[valid_mask].values

    # Scale with RobustScaler (resistant to outliers)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # Fit Isolation Forest
    clf = IsolationForest(
        n_estimators=N_ESTIMATORS,
        contamination=ANOMALY_CONTAMINATION,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        bootstrap=False,
        max_samples="auto",
    )
    clf.fit(X_scaled)

    scores = clf.score_samples(X_scaled)   # negative avg log-likelihood; lower = more anomalous
    labels = clf.predict(X_scaled)         # -1 = anomaly, +1 = normal

    # Write back to DataFrame
    df.loc[valid_mask, "anomaly_score"] = scores
    df.loc[valid_mask, "is_anomaly"]    = labels == -1

    # Build percentile bands
    score_series = pd.Series(scores)
    p5  = score_series.quantile(0.05)
    p15 = score_series.quantile(0.15)

    df.loc[valid_mask, "anomaly_band"] = "Normal"
    df.loc[valid_mask & (df["anomaly_score"] <= p15), "anomaly_band"] = "Moderate"
    df.loc[valid_mask & (df["anomaly_score"] <= p5),  "anomaly_band"] = "Critical"

    # Generate contextual labels for flagged anomalies
    df = _label_anomalies(df, valid_mask)

    n_anomalies = int(df["is_anomaly"].sum())
    logger.info("Anomaly detection: %d anomalies (%.1f%%) across %d rows.",
                n_anomalies, 100 * n_anomalies / valid_mask.sum(), valid_mask.sum())
    return df


def get_anomaly_summary(df: pd.DataFrame) -> dict:
    """
    Return a structured anomaly detection summary.

    Parameters
    ----------
    df : pd.DataFrame
        Output of detect_anomalies().

    Returns
    -------
    dict
    """
    if "is_anomaly" not in df.columns:
        return {"total_anomalies": 0, "pct_anomalies": 0.0, "bands": {}}

    anomalies = df[df["is_anomaly"]]
    return {
        "total_rows":       len(df),
        "total_anomalies":  int(df["is_anomaly"].sum()),
        "pct_anomalies":    round(100 * df["is_anomaly"].mean(), 2),
        "first_anomaly":    str(anomalies["date"].min().date()) if len(anomalies) else "N/A",
        "last_anomaly":     str(anomalies["date"].max().date()) if len(anomalies) else "N/A",
        "bands":            df["anomaly_band"].value_counts().to_dict(),
        "labels":           anomalies["anomaly_label"].value_counts().head(5).to_dict(),
    }


def get_anomaly_table(df: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    """
    Return the top-N most anomalous records sorted by anomaly score.

    Parameters
    ----------
    df : pd.DataFrame
    n  : int

    Returns
    -------
    pd.DataFrame
    """
    if "is_anomaly" not in df.columns:
        return pd.DataFrame()

    cols = ["date", "anomaly_score", "anomaly_band", "anomaly_label",
            "transfer_efficiency_pct", "discharge_effectiveness_pct",
            "daily_backlog", "cbp_custody", "hhs_care"]
    available = [c for c in cols if c in df.columns]

    return (
        df[df["is_anomaly"]][available]
        .sort_values("anomaly_score")     # most anomalous first
        .head(n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _label_anomalies(df: pd.DataFrame, valid_mask: "pd.Series[bool]") -> pd.DataFrame:
    """
    Assign a human-readable label to each anomaly row based on which
    feature deviates most from its historical median.
    """
    anomaly_mask = valid_mask & df["is_anomaly"]

    for idx in df[anomaly_mask].index:
        row     = df.loc[idx]
        labels  = []

        te  = row.get("transfer_efficiency_pct",    np.nan)
        de  = row.get("discharge_effectiveness_pct", np.nan)
        tp  = row.get("throughput_rate_pct",        np.nan)
        bl  = row.get("daily_backlog",              np.nan)
        cbp = row.get("cbp_custody",               np.nan)
        hhs = row.get("hhs_care",                  np.nan)

        # Compare against dataset-wide medians (rough heuristic)
        if not np.isnan(te)  and te  < df["transfer_efficiency_pct"].median()    * 0.7:
            labels.append("Low Transfer Efficiency")
        if not np.isnan(de)  and de  < df["discharge_effectiveness_pct"].median() * 0.5:
            labels.append("Low Discharge Rate")
        if not np.isnan(tp)  and tp  < df["throughput_rate_pct"].median()         * 0.7:
            labels.append("Low Throughput")
        if not np.isnan(bl)  and bl  > df["daily_backlog"].quantile(0.90):
            labels.append("High Backlog Spike")
        if not np.isnan(cbp) and cbp > df["cbp_custody"].quantile(0.90):
            labels.append("CBP Population Spike")
        if not np.isnan(hhs) and hhs > df["hhs_care"].quantile(0.90):
            labels.append("HHS Population Spike")
        if not np.isnan(hhs) and hhs < df["hhs_care"].quantile(0.10):
            labels.append("Unusually Low HHS Population")

        df.loc[idx, "anomaly_label"] = ", ".join(labels) if labels else "Multi-Feature Anomaly"

    return df
