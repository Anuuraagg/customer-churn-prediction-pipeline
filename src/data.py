"""Dataset loading, downloading, and initial cleaning utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple
import urllib.request

import numpy as np
import pandas as pd

from src.config import (
    DEFAULT_DATASET_PATH,
    ID_COLUMNS,
    RAW_CATEGORICAL_FEATURES,
    RAW_NUMERIC_FEATURES,
    TARGET_COLUMN,
    TELCO_DATASET_URLS,
)

logger = logging.getLogger(__name__)


def download_telco_dataset(destination: Path = DEFAULT_DATASET_PATH) -> Path:
    """Download the real-world IBM Telco Customer Churn CSV dataset if not present.

    Args:
        destination: Local filesystem path where the CSV will be saved.

    Returns:
        Path to the saved dataset file.

    Raises:
        RuntimeError: If all configured mirror URLs fail.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and destination.stat().st_size > 0:
        logger.info("Using existing dataset at %s", destination)
        return destination

    errors: list[str] = []
    for url in TELCO_DATASET_URLS:
        try:
            logger.info("Downloading Telco churn dataset from %s", url)
            urllib.request.urlretrieve(url, destination)
            if destination.exists() and destination.stat().st_size > 0:
                logger.info("Dataset downloaded to %s (%d bytes)", destination, destination.stat().st_size)
                return destination
        except Exception as exc:  # pragma: no cover - network fallback
            errors.append(f"{url}: {exc}")

    raise RuntimeError(
        "Failed to download Telco Customer Churn dataset from all sources:\n" + "\n".join(errors)
    )


def clean_raw_dataframe(df: pd.DataFrame, require_target: bool = True) -> pd.DataFrame:
    """Clean raw customer churn dataframe without leaking split statistics.

    Performs deterministic row/type cleaning:
    - Strips whitespace from string columns and converts blank strings to NaN.
    - Drops identifier columns (e.g. ``customerID``) and exact duplicate rows.
    - Coerces numeric columns (e.g. ``TotalCharges`` blank strings -> NaN for imputation).
    - Maps binary ``Churn`` target (``Yes``/``No``) to ``1``/``0`` when present.

    Args:
        df: Raw input dataframe.
        require_target: Whether the target column must be present and valid.

    Returns:
        Cleaned dataframe ready for train/test splitting or inference.
    """
    cleaned = df.copy()

    # Drop identifier columns if present
    cols_to_drop = [col for col in ID_COLUMNS if col in cleaned.columns]
    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    if require_target:
        cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Normalize string whitespace and convert empty/blank strings to NaN
    object_cols = cleaned.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        cleaned[col] = cleaned[col].astype("string").str.strip()
        cleaned.loc[cleaned[col] == "", col] = pd.NA

    # Normalize SeniorCitizen to 0/1 numeric if passed as Yes/No
    if "SeniorCitizen" in cleaned.columns and pd.api.types.is_string_dtype(cleaned["SeniorCitizen"]):
        cleaned["SeniorCitizen"] = (
            cleaned["SeniorCitizen"].replace({"Yes": 1, "No": 0}).pipe(pd.to_numeric, errors="coerce")
        )

    # Coerce numeric columns cleanly (e.g., TotalCharges has blanks for tenure == 0)
    for col in RAW_NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Ensure expected categorical columns exist as standard object/string with np.nan for missing
    for col in RAW_CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(object).where(cleaned[col].notna(), np.nan)

    if TARGET_COLUMN in cleaned.columns:
        target_series = cleaned[TARGET_COLUMN]
        if target_series.dtype == object or str(target_series.dtype) == "string":
            target_map = {"Yes": 1, "No": 0, "1": 1, "0": 0}
            cleaned[TARGET_COLUMN] = target_series.astype(str).str.strip().map(target_map)
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
        cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    elif require_target:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' in dataset.")

    return cleaned


def load_dataset(
    csv_path: Path = DEFAULT_DATASET_PATH,
    auto_download: bool = True,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Load, clean, and split the dataset into feature matrix ``X`` and target ``y``.

    Args:
        csv_path: Path to CSV dataset file.
        auto_download: Whether to download the dataset if ``csv_path`` does not exist.

    Returns:
        Tuple of ``(X, y)`` where ``X`` contains raw feature columns and ``y`` is binary int.
    """
    if not csv_path.exists():
        if auto_download:
            download_telco_dataset(csv_path)
        else:
            raise FileNotFoundError(f"Dataset not found at {csv_path}")

    raw_df = pd.read_csv(csv_path)
    cleaned_df = clean_raw_dataframe(raw_df, require_target=True)

    y = cleaned_df[TARGET_COLUMN].copy()
    X = cleaned_df.drop(columns=[TARGET_COLUMN])
    return X, y
