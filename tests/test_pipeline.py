"""Unit and integration tests for the Customer Churn Prediction Pipeline and FastAPI service."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from src.api import create_app, registry
from src.config import METADATA_ARTIFACT_PATH, MODEL_ARTIFACT_PATH
from src.data import clean_raw_dataframe
from src.evaluation import compute_business_impact, find_optimal_threshold
from src.features import ChurnFeatureEngineer, build_preprocessor


SAMPLE_HIGH_RISK_CUSTOMER = {
    "gender": "Female",
    "SeniorCitizen": 0,
    "Partner": "No",
    "Dependents": "No",
    "tenure": 2,
    "PhoneService": "Yes",
    "MultipleLines": "No",
    "InternetService": "Fiber optic",
    "OnlineSecurity": "No",
    "OnlineBackup": "No",
    "DeviceProtection": "No",
    "TechSupport": "No",
    "StreamingTV": "Yes",
    "StreamingMovies": "Yes",
    "Contract": "Month-to-month",
    "PaperlessBilling": "Yes",
    "PaymentMethod": "Electronic check",
    "MonthlyCharges": 95.5,
    "TotalCharges": 191.0,
}

SAMPLE_LOW_RISK_CUSTOMER = {
    "gender": "Male",
    "SeniorCitizen": 0,
    "Partner": "Yes",
    "Dependents": "Yes",
    "tenure": 60,
    "PhoneService": "Yes",
    "MultipleLines": "Yes",
    "InternetService": "DSL",
    "OnlineSecurity": "Yes",
    "OnlineBackup": "Yes",
    "DeviceProtection": "Yes",
    "TechSupport": "Yes",
    "StreamingTV": "No",
    "StreamingMovies": "No",
    "Contract": "Two year",
    "PaperlessBilling": "No",
    "PaymentMethod": "Bank transfer (automatic)",
    "MonthlyCharges": 64.0,
    "TotalCharges": 3840.0,
}


def test_clean_raw_dataframe_handles_blank_total_charges_and_drops_id():
    raw = pd.DataFrame(
        [
            {**SAMPLE_HIGH_RISK_CUSTOMER, "customerID": "0001-TEST", "TotalCharges": " ", "Churn": "Yes"},
            {**SAMPLE_LOW_RISK_CUSTOMER, "customerID": "0002-TEST", "TotalCharges": "3840.0", "Churn": "No"},
        ]
    )
    cleaned = clean_raw_dataframe(raw, require_target=True)

    assert "customerID" not in cleaned.columns
    assert pd.isna(cleaned.loc[0, "TotalCharges"])
    assert cleaned.loc[1, "TotalCharges"] == pytest.approx(3840.0)
    assert cleaned["Churn"].tolist() == [1, 0]


def test_feature_engineer_creates_expected_features_and_handles_zero_tenure():
    row_zero_tenure = {**SAMPLE_HIGH_RISK_CUSTOMER, "tenure": 0, "TotalCharges": np.nan}
    df = pd.DataFrame([row_zero_tenure, SAMPLE_LOW_RISK_CUSTOMER])

    engineered = ChurnFeatureEngineer().transform(df)

    expected_cols = {
        "avg_monthly_spend",
        "charge_ratio",
        "tenure_group",
        "service_count",
        "has_auto_payment",
        "support_service_ratio",
    }
    assert expected_cols.issubset(set(engineered.columns))
    assert engineered.loc[0, "tenure_group"] == "0-12m"
    assert engineered.loc[1, "tenure_group"] == "49m+"
    assert engineered.loc[0, "avg_monthly_spend"] == pytest.approx(95.5)
    assert engineered.loc[0, "service_count"] == 2.0
    assert engineered.loc[1, "service_count"] == 4.0
    assert engineered.loc[0, "has_auto_payment"] == 0.0
    assert engineered.loc[1, "has_auto_payment"] == 1.0


def test_preprocessor_scales_numeric_and_one_hot_encodes_categorical():
    df = pd.DataFrame([SAMPLE_HIGH_RISK_CUSTOMER, SAMPLE_LOW_RISK_CUSTOMER])
    engineered = ChurnFeatureEngineer().transform(df)
    preprocessor = build_preprocessor()
    transformed = preprocessor.fit_transform(engineered)

    assert not np.isnan(transformed).any()
    assert transformed.shape[0] == 2
    assert transformed.shape[1] > df.shape[1]


def test_business_impact_and_threshold_optimization():
    y_true = np.array([1, 1, 0, 0, 1, 0])
    y_prob = np.array([0.85, 0.70, 0.60, 0.15, 0.55, 0.10])

    threshold, net_val = find_optimal_threshold(y_true, y_prob)
    assert 0.10 <= threshold <= 0.90
    assert net_val > 0

    impact = compute_business_impact(y_true, (y_prob >= threshold).astype(int))
    assert impact["net_retention_value"] == pytest.approx(net_val)


def test_api_endpoints_end_to_end():
    if not MODEL_ARTIFACT_PATH.exists():
        pytest.skip("Model artifact not trained yet.")

    registry.load(model_path=MODEL_ARTIFACT_PATH, metadata_path=METADATA_ARTIFACT_PATH)
    app = create_app(model_path=MODEL_ARTIFACT_PATH, metadata_path=METADATA_ARTIFACT_PATH)

    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True

        info_resp = client.get("/model-info")
        assert info_resp.status_code == 200
        assert "selected_model" in info_resp.json()

        pred_resp = client.post("/predict", json=SAMPLE_HIGH_RISK_CUSTOMER)
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert 0.0 <= pred_data["churn_probability"] <= 1.0
        assert pred_data["churn_prediction"] in (0, 1)
        assert pred_data["risk_tier"] in ("Low", "Medium", "High")

        # Validate batch scoring and ordering of risk probabilities
        batch_resp = client.post(
            "/predict/batch",
            json={"customers": [SAMPLE_HIGH_RISK_CUSTOMER, SAMPLE_LOW_RISK_CUSTOMER]},
        )
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["count"] == 2
        p_high = batch_data["predictions"][0]["churn_probability"]
        p_low = batch_data["predictions"][1]["churn_probability"]
        assert p_high > p_low

        # Validate missing TotalCharges is accepted and imputed cleanly
        partial_customer = {k: v for k, v in SAMPLE_HIGH_RISK_CUSTOMER.items() if k != "TotalCharges"}
        partial_resp = client.post("/predict", json=partial_customer)
        assert partial_resp.status_code == 200

        # Invalid categorical value should trigger 422 validation error
        bad_payload = {**SAMPLE_HIGH_RISK_CUSTOMER, "Contract": "Lifetime"}
        bad_resp = client.post("/predict", json=bad_payload)
        assert bad_resp.status_code == 422
