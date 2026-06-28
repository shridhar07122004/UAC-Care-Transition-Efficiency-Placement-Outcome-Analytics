"""
src/preprocessing.py
--------------------
Clean and standardise the raw UAC DataFrame produced by data_loader.py.
Handles the real HHS dataset's specific quirks:
  - Long-format dates: "December 21, 2025"
  - Missing / sparse weekday-only entries (no weekends)
  - Numeric strings left as str after data_loader (comma already stripped)
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .data_loader import (
    COL_DATE,
    COL_APPREHENDED,
    COL_CBP_CUSTODY,
    COL_TRANSFERRED,
    COL_HHS_CARE,
    COL_DISCHARGED,
    NUMERIC_COLUMNS,
)

logger = logging.getLogger(__name__)

# Friendly short names used throughout the rest of the codebase
FRIENDLY_NAMES = {
    COL_APPREHENDED: "apprehended",
    COL_CBP_CUSTODY: "cbp_custody",
    COL_TRANSFERRED: "transferred",
    COL_HHS_CARE:    "hhs_care",
    COL_DISCHARGED:  "discharged",
}

# Date format used in the real HHS file: "December 21, 2025"
_DATE_FORMAT = "%B %d, %Y"

# Stock/population columns: forward-fill across gaps (value persists day-to-day)
_STOCK_COLS = [COL_CBP_CUSTODY, COL_HHS_CARE]

# Flow/transactional columns: zero-fill on gap days (no activity on weekends/holidays)
_FLOW_COLS  = [COL_APPREHENDED, COL_TRANSFERRED, COL_DISCHARGED]


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Run the full preprocessing pipeline on the real HHS dataset.

    Steps
    -----
    1. Copy to avoid mutating input.
    2. Parse long-format Date strings ("December 21, 2025").
    3. Drop rows with unparseable / missing dates.
    4. Remove duplicate dates (keep first occurrence).
    5. Sort chronologically (oldest first).
    6. Coerce all numeric columns to float64 (strings already comma-cleaned).
    7. Remove rows with negative numeric values.
    8. Reindex to a full daily calendar and forward-fill gaps (weekends/holidays).
    9. Fill any remaining NaN with 0.
    10. Cast to int64.
    11. Rename to friendly snake_case column names.
    12. Reset index.

    Parameters
    ----------
    df : pd.DataFrame
        Raw DataFrame from data_loader.load_dataset().

    Returns
    -------
    pd.DataFrame
        Cleaned, daily-sorted DataFrame with friendly column names.
    """
    df = df.copy()

    # ── Step 2 — Parse long-format dates ──────────────────────────────────────
    df[COL_DATE] = pd.to_datetime(df[COL_DATE], format=_DATE_FORMAT, errors="coerce")

    # ── Step 3 — Drop unparseable dates ───────────────────────────────────────
    pre_len = len(df)
    df = df.dropna(subset=[COL_DATE])
    if len(df) < pre_len:
        logger.warning("Dropped %d rows with invalid/missing dates.", pre_len - len(df))

    # ── Step 4 — Deduplicate on date ──────────────────────────────────────────
    dup_count = df[COL_DATE].duplicated().sum()
    if dup_count:
        logger.warning("Dropping %d duplicate date rows.", dup_count)
        df = df.drop_duplicates(subset=[COL_DATE], keep="first")

    # ── Step 5 — Sort chronologically ─────────────────────────────────────────
    df = df.sort_values(COL_DATE).reset_index(drop=True)

    # ── Step 6 — Coerce numerics ───────────────────────────────────────────────
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # ── Step 7 — Remove negatives ─────────────────────────────────────────────
    neg_mask = (df[NUMERIC_COLUMNS] < 0).any(axis=1)
    if neg_mask.any():
        logger.warning("Removing %d rows with negative values.", neg_mask.sum())
        df = df[~neg_mask]

    # ── Step 8 — Reindex to full daily calendar with smart fill ────────────────
    # Stock columns (cbp_custody, hhs_care): forward-fill (population persists)
    # Flow columns (apprehended, transferred, discharged): fill with 0 (no weekend activity)
    full_range = pd.date_range(df[COL_DATE].min(), df[COL_DATE].max(), freq="D")
    df = df.set_index(COL_DATE).reindex(full_range)
    df.index.name = COL_DATE

    # Stock: forward-fill then back-fill
    for col in _STOCK_COLS:
        if col in df.columns:
            df[col] = df[col].ffill().bfill()

    # Flow: fill gaps with 0 (weekend = no intake/transfers/discharges reported)
    for col in _FLOW_COLS:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # ── Step 9-10 — Fill remaining NaN and cast ───────────────────────────────
    df[NUMERIC_COLUMNS] = df[NUMERIC_COLUMNS].fillna(0).astype(np.int64)

    # ── Step 11 — Rename columns ──────────────────────────────────────────────
    df = df.rename(columns=FRIENDLY_NAMES)
    df = df.reset_index().rename(columns={COL_DATE: "date"})

    # ── Step 12 — Final reset ─────────────────────────────────────────────────
    df = df.reset_index(drop=True)

    logger.info(
        "Preprocessing complete: %d rows, %s to %s.",
        len(df),
        df["date"].min().date(),
        df["date"].max().date(),
    )
    return df


def get_cleaned_summary(df: pd.DataFrame) -> dict:
    """
    Return a simple summary of the cleaned DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Output of preprocess().

    Returns
    -------
    dict
        Summary statistics.
    """
    return {
        "rows":       len(df),
        "date_start": str(df["date"].min().date()),
        "date_end":   str(df["date"].max().date()),
        "columns":    list(df.columns),
        "null_check": df.isnull().sum().to_dict(),
        "dtypes":     df.dtypes.astype(str).to_dict(),
    }
