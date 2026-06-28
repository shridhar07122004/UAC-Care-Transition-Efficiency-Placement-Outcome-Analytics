"""
src/__init__.py
---------------
Package init — exposes all public module functions and the
load_and_process() convenience pipeline entry point.
"""

from .data_loader         import load_dataset, get_validation_report
from .preprocessing       import preprocess, get_cleaned_summary
from .feature_engineering import engineer_features, get_feature_summary
from .kpi_engine          import compute_kpis, compute_monthly_kpis
from .bottleneck_detector import (
    detect_bottlenecks,
    get_active_alerts,
    bottleneck_summary,
    get_bottleneck_trend_df,
)
from .anomaly_detector    import (
    detect_anomalies,
    get_anomaly_summary,
    get_anomaly_table,
)
from .recommendation_engine import (
    generate_recommendations,
    get_overall_risk,
    get_risk_score,
)
from .forecasting import run_forecasts, get_forecast_summary

__all__ = [
    "load_dataset", "get_validation_report",
    "preprocess", "get_cleaned_summary",
    "engineer_features", "get_feature_summary",
    "compute_kpis", "compute_monthly_kpis",
    "detect_bottlenecks", "get_active_alerts", "bottleneck_summary", "get_bottleneck_trend_df",
    "detect_anomalies", "get_anomaly_summary", "get_anomaly_table",
    "generate_recommendations", "get_overall_risk", "get_risk_score",
    "run_forecasts", "get_forecast_summary",
    "load_and_process",
]


def load_and_process(filepath: str) -> dict:
    """
    Full preprocessing pipeline:
    Load → Clean → Engineer Features → Detect Anomalies → Compute KPIs.

    Parameters
    ----------
    filepath : str

    Returns
    -------
    dict
        {raw_df, clean_df, enriched_df, kpis, monthly_kpis}
    """
    raw_df   = load_dataset(filepath)
    clean_df = preprocess(raw_df)
    enriched = engineer_features(clean_df)
    enriched = detect_anomalies(enriched)
    kpis     = compute_kpis(enriched)
    monthly  = compute_monthly_kpis(enriched)

    return {
        "raw_df":       raw_df,
        "clean_df":     clean_df,
        "enriched_df":  enriched,
        "kpis":         kpis,
        "monthly_kpis": monthly,
    }
