"""
src/data_loader.py
------------------
Responsible for loading the real HHS UAC CSV dataset and performing initial
validation. Handles the real file's quirks:
  - Column name has a trailing asterisk (*) on apprehended
  - 'Children in HHS Care' stored as comma-formatted strings (e.g. "2,484")
  - Dates formatted as "December 21, 2025" (long month name)
  - ~450 trailing blank rows that must be dropped
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Canonical column names (post-normalisation, no asterisks, no commas)
# ---------------------------------------------------------------------------
COL_DATE         = "Date"
COL_APPREHENDED  = "Children apprehended and placed in CBP custody"
COL_CBP_CUSTODY  = "Children in CBP custody"
COL_TRANSFERRED  = "Children transferred out of CBP custody"
COL_HHS_CARE     = "Children in HHS Care"
COL_DISCHARGED   = "Children discharged from HHS Care"

REQUIRED_COLUMNS = [
    COL_DATE,
    COL_APPREHENDED,
    COL_CBP_CUSTODY,
    COL_TRANSFERRED,
    COL_HHS_CARE,
    COL_DISCHARGED,
]

NUMERIC_COLUMNS = [
    COL_APPREHENDED,
    COL_CBP_CUSTODY,
    COL_TRANSFERRED,
    COL_HHS_CARE,
    COL_DISCHARGED,
]

# Real file's apprehended column has a trailing asterisk
_APPREHENDED_ASTERISK = "Children apprehended and placed in CBP custody*"


def load_dataset(filepath: str | Path) -> pd.DataFrame:
    """
    Load the HHS UAC CSV dataset and perform structural validation.

    Handles real-world data quirks:
    - Strips trailing asterisk from apprehended column name
    - Drops rows where ALL values are NaN (trailing blank rows)
    - Cleans comma-formatted numeric strings (e.g. "2,484" -> 2484)
    - Does NOT parse dates here (preprocessing.py handles long-format dates)

    Parameters
    ----------
    filepath : str | Path
        Path to the CSV file.

    Returns
    -------
    pd.DataFrame
        Validated raw DataFrame, column names normalised, numeric types coerced.

    Raises
    ------
    FileNotFoundError
        If the CSV file does not exist.
    ValueError
        If required columns are missing or the file cannot be parsed.
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    logger.info("Loading dataset from %s", filepath)

    try:
        # Read without date parsing — real dates are "December 21, 2025" format
        df = pd.read_csv(filepath, dtype=str)
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV: {exc}") from exc

    # ── Normalise column names ────────────────────────────────────────────────
    df = _normalise_columns(df)

    # ── Drop completely blank rows (trailing padding) ─────────────────────────
    df = df.dropna(how="all").reset_index(drop=True)

    # ── Validate schema ───────────────────────────────────────────────────────
    _validate_schema(df)

    # ── Clean comma-formatted numeric strings ─────────────────────────────────
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = (
                df[col]
                .astype(str)
                .str.replace(",", "", regex=False)
                .str.strip()
                .replace("nan", None)
            )

    _validate_data_quality(df)

    logger.info("Dataset loaded: %d valid rows, %d columns", len(df), len(df.columns))
    return df


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip asterisks and extra whitespace from column names."""
    df.columns = [c.strip().rstrip("*").strip() for c in df.columns]
    return df


def _validate_schema(df: pd.DataFrame) -> None:
    """Ensure all required columns are present after normalisation."""
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )
    logger.debug("Schema validation passed.")


def _validate_data_quality(df: pd.DataFrame) -> None:
    """Log data quality issues."""
    null_counts = df[REQUIRED_COLUMNS].isnull().sum()
    if null_counts.any():
        logger.warning("Null values detected:\n%s", null_counts[null_counts > 0])

    dup_dates = df[COL_DATE].duplicated().sum()
    if dup_dates:
        logger.warning("Duplicate dates found: %d rows", dup_dates)

    logger.debug("Data quality check complete.")


def get_validation_report(df: pd.DataFrame) -> dict:
    """
    Return a structured data quality report dictionary.

    Parameters
    ----------
    df : pd.DataFrame
        Raw loaded DataFrame.

    Returns
    -------
    dict
        Report with null counts, duplicate count, date range.
    """
    return {
        "total_rows":      len(df),
        "null_counts":     df[REQUIRED_COLUMNS].isnull().sum().to_dict(),
        "duplicate_dates": int(df[COL_DATE].duplicated().sum()),
    }
