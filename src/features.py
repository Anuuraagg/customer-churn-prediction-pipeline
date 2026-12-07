"""Feature engineering and Scikit-learn preprocessing transformers."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ADDON_SERVICE_COLUMNS,
    ALL_CATEGORICAL_FEATURES,
    ALL_NUMERIC_FEATURES,
    RAW_NUMERIC_FEATURES,
    SUPPORT_SERVICE_COLUMNS,
)


class ChurnFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-specific feature engineering transformer for subscription churn data.

    Creates six actionable customer lifecycle, spend, and engagement features:
    1. ``avg_monthly_spend``: Historical average monthly revenue per tenure month.
    2. ``charge_ratio``: Ratio of current monthly bill to historical average monthly spend.
    3. ``tenure_group``: Lifecycle tenure stage bucket (``0-12m``, ``13-24m``, ``25-48m``, ``49m+``).
    4. ``service_count``: Number of active add-on services (ecosystem stickiness).
    5. ``has_auto_payment``: Binary flag indicating automated payment enrollment.
    6. ``support_service_ratio``: Share of active add-ons that are security/support services.
    """

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> "ChurnFeatureEngineer":
        """Stateless transformer fit method for Scikit-learn Pipeline compatibility."""
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Engineer new features on a copy of the input dataframe."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError("ChurnFeatureEngineer expects a pandas DataFrame.")

        df = X.copy()

        # Coerce numeric columns safely in case raw inference input has string/None values
        for col in RAW_NUMERIC_FEATURES:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

        tenure = df["tenure"].fillna(0.0).clip(lower=0.0)
        monthly_charges = df["MonthlyCharges"].fillna(0.0).clip(lower=0.0)
        total_charges = df["TotalCharges"].copy()

        # For brand-new customers (tenure == 0) or missing TotalCharges, fall back cleanly
        missing_total = total_charges.isna() | (total_charges <= 0)
        total_charges = np.where(
            missing_total,
            monthly_charges * np.maximum(tenure, 1.0),
            total_charges,
        )

        # 1. Average monthly spend across customer tenure
        avg_monthly_spend = np.where(
            tenure > 0,
            total_charges / np.maximum(tenure, 1.0),
            monthly_charges,
        )
        df["avg_monthly_spend"] = np.round(avg_monthly_spend, 4)

        # 2. Bill-shock / price-change ratio: current monthly charges vs historical average
        df["charge_ratio"] = np.where(
            avg_monthly_spend > 0,
            monthly_charges / np.maximum(avg_monthly_spend, 1e-5),
            1.0,
        )

        # 3. Tenure lifecycle groups (categorical, one-hot encoded downstream)
        df["tenure_group"] = pd.cut(
            tenure,
            bins=[-0.1, 12, 24, 48, float("inf")],
            labels=["0-12m", "13-24m", "25-48m", "49m+"],
        ).astype(object)
        df["tenure_group"] = df["tenure_group"].fillna("0-12m")

        # 4. Total subscribed add-on services
        service_count = np.zeros(len(df), dtype=float)
        for col in ADDON_SERVICE_COLUMNS:
            if col in df.columns:
                service_count += (df[col].astype(str).str.strip() == "Yes").astype(float)
        df["service_count"] = service_count

        # 5. Automated billing enrollment flag
        if "PaymentMethod" in df.columns:
            df["has_auto_payment"] = (
                df["PaymentMethod"].astype(str).str.lower().str.contains("automatic", na=False)
            ).astype(float)
        else:
            df["has_auto_payment"] = 0.0

        # 6. Support/security service penetration relative to total add-ons
        support_count = np.zeros(len(df), dtype=float)
        for col in SUPPORT_SERVICE_COLUMNS:
            if col in df.columns:
                support_count += (df[col].astype(str).str.strip() == "Yes").astype(float)
        df["support_service_ratio"] = np.where(
            service_count > 0,
            support_count / np.maximum(service_count, 1.0),
            0.0,
        )

        return df


def build_preprocessor() -> ColumnTransformer:
    """Build the Scikit-learn preprocessing ColumnTransformer.

    - Numerical features (raw + engineered): median imputation + standard scaling.
    - Categorical features (raw + engineered): most-frequent imputation + one-hot encoding.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, ALL_NUMERIC_FEATURES),
            ("cat", categorical_pipeline, ALL_CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
