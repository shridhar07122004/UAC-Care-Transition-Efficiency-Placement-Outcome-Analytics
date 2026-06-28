"""
src/forecasting.py
------------------
Phase 6 — Prophet Time-Series Forecasting Engine
=================================================
Generates configurable-horizon forward forecasts for four key UAC
operational metrics using Meta's Prophet model.

Metrics forecasted
------------------
1. apprehended  — Daily intake (apprehensions)
2. transferred  — Daily CBP → HHS transfers
3. hhs_care     — HHS Care population (stock)
4. discharged   — Daily discharges to sponsors

Forecast output
---------------
Each forecast DataFrame contains:
  ds           : date
  yhat         : point forecast
  yhat_lower   : lower confidence bound
  yhat_upper   : upper confidence bound
  trend        : underlying trend component
  actual       : historical actual (NaN for future dates)

Design notes
------------
- Uses weekly seasonality (UAC data is business-day with weekend gaps)
- Yearly seasonality captures spring surge patterns
- changepoint_prior_scale=0.15 balances fit vs. over-reaction to transients
- interval_width=0.80 gives an 80 % prediction interval
- Negative predictions are clipped to zero
"""

from __future__ import annotations

import logging
import warnings
from typing import Dict

import pandas as pd

logger = logging.getLogger(__name__)

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DEFAULT_HORIZON = 30   # days

FORECAST_TARGETS: Dict[str, str] = {
    "apprehended": "Future Apprehensions",
    "transferred": "Future Transfers",
    "hhs_care":    "Future HHS Population",
    "discharged":  "Future Discharges",
}

PROPHET_PARAMS = {
    "yearly_seasonality":   True,
    "weekly_seasonality":   True,
    "daily_seasonality":    False,
    "changepoint_prior_scale":  0.15,
    "seasonality_prior_scale":  12.0,
    "interval_width":           0.80,
    "uncertainty_samples":      1000,
}


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_forecasts(
    df: pd.DataFrame,
    horizon: int = DEFAULT_HORIZON,
) -> Dict[str, pd.DataFrame]:
    """
    Run Prophet forecasts for all four target metrics.

    Parameters
    ----------
    df : pd.DataFrame
        Enriched DataFrame from feature_engineering.engineer_features().
    horizon : int
        Number of days to forecast into the future.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys match FORECAST_TARGETS. Each value is a Prophet forecast
        DataFrame with columns: ds, yhat, yhat_lower, yhat_upper, trend, actual.
        Returns an empty dict if Prophet is not installed.
    """
    try:
        from prophet import Prophet   # noqa: F401
    except ImportError:
        logger.error("Prophet is not installed. Run: pip install prophet")
        return {}

    results: Dict[str, pd.DataFrame] = {}

    for col, label in FORECAST_TARGETS.items():
        if col not in df.columns:
            logger.warning("Column '%s' not found; skipping forecast.", col)
            continue

        logger.info("Fitting Prophet for '%s' (%s)…", col, label)
        try:
            results[col] = _fit_and_forecast(df, col, horizon)
            logger.info("Forecast complete for '%s': %d-day horizon.", col, horizon)
        except Exception as exc:
            logger.error("Forecast failed for '%s': %s", col, exc, exc_info=True)

    return results


def get_forecast_summary(results: Dict[str, pd.DataFrame]) -> dict:
    """
    Extract peak predictions and end-of-horizon CI for each metric.

    Parameters
    ----------
    results : dict[str, pd.DataFrame]

    Returns
    -------
    dict
        {column -> {max_yhat, min_yhat, final_yhat, final_lower, final_upper, trend_direction}}
    """
    summary = {}
    for col, fc in results.items():
        future = fc[fc["actual"].isna()]
        if future.empty:
            continue
        last = future.iloc[-1]
        # Trend direction: compare last forecast vs first forecast value
        trend_start = float(future["yhat"].iloc[0])
        trend_end   = float(last["yhat"])
        trend_dir   = "Rising" if trend_end > trend_start * 1.02 else (
                      "Falling" if trend_end < trend_start * 0.98 else "Stable")
        summary[col] = {
            "max_predicted":   round(float(future["yhat"].max()), 1),
            "min_predicted":   round(float(future["yhat"].min()), 1),
            "final_yhat":      round(float(last["yhat"]),       1),
            "final_lower":     round(float(last["yhat_lower"]), 1),
            "final_upper":     round(float(last["yhat_upper"]), 1),
            "trend_direction": trend_dir,
        }
    return summary


def get_model_components(df: pd.DataFrame, col: str) -> Dict[str, pd.DataFrame]:
    """
    Return Prophet decomposition components (trend, weekly, yearly).

    Parameters
    ----------
    df : pd.DataFrame
    col : str

    Returns
    -------
    dict
        {component_name -> DataFrame with ds, values}
    """
    try:
        from prophet import Prophet
    except ImportError:
        return {}

    prophet_df = _prepare_prophet_df(df, col)
    if prophet_df is None or len(prophet_df) < 14:
        return {}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(**PROPHET_PARAMS)
        model.fit(prophet_df)
        future = model.make_future_dataframe(periods=0)
        forecast = model.predict(future)

    components = {}
    if "trend" in forecast.columns:
        components["trend"] = forecast[["ds", "trend"]].copy()
    if "weekly" in forecast.columns:
        components["weekly"] = forecast[["ds", "weekly"]].copy()
    if "yearly" in forecast.columns:
        components["yearly"] = forecast[["ds", "yearly"]].copy()
    return components


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _prepare_prophet_df(df: pd.DataFrame, col: str) -> pd.DataFrame | None:
    """Build a clean Prophet-format df (ds, y) from the enriched DataFrame."""
    prophet_df = (
        df[["date", col]]
        .rename(columns={"date": "ds", col: "y"})
        .dropna()
        .copy()
    )
    prophet_df["y"] = pd.to_numeric(prophet_df["y"], errors="coerce").clip(lower=0)
    prophet_df = prophet_df.dropna()

    if len(prophet_df) < 14:
        logger.warning("Insufficient data for '%s' forecast (%d rows).", col, len(prophet_df))
        return None
    return prophet_df


def _fit_and_forecast(
    df: pd.DataFrame,
    col: str,
    horizon: int,
) -> pd.DataFrame:
    """
    Fit a Prophet model and produce a forecast for *horizon* future days.

    Returns
    -------
    pd.DataFrame
        Columns: ds, yhat, yhat_lower, yhat_upper, trend, actual
    """
    from prophet import Prophet

    prophet_df = _prepare_prophet_df(df, col)
    if prophet_df is None:
        raise ValueError(f"Could not prepare data for '{col}'.")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(**PROPHET_PARAMS)
        model.fit(prophet_df)

    future   = model.make_future_dataframe(periods=horizon)
    forecast = model.predict(future)

    # Clip to non-negative
    for fcol in ["yhat", "yhat_lower", "yhat_upper"]:
        forecast[fcol] = forecast[fcol].clip(lower=0)

    result = forecast[["ds", "yhat", "yhat_lower", "yhat_upper", "trend"]].copy()
    result = result.merge(
        prophet_df.rename(columns={"y": "actual"}),
        on="ds",
        how="left",
    )
    return result
