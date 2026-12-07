"""Pydantic schemas for the Customer Churn Prediction REST API."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    """Input payload describing a subscription customer."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "Yes",
                "Dependents": "No",
                "tenure": 3,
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
                "MonthlyCharges": 89.85,
                "TotalCharges": 269.55,
            }
        }
    )

    gender: Literal["Female", "Male"] = Field(..., description="Customer gender.")
    SeniorCitizen: Literal[0, 1] = Field(..., description="Whether customer is a senior citizen (1) or not (0).")
    Partner: Literal["Yes", "No"] = Field(..., description="Whether customer has a partner.")
    Dependents: Literal["Yes", "No"] = Field(..., description="Whether customer has dependents.")
    tenure: int = Field(..., ge=0, le=120, description="Number of months the customer has stayed.")
    PhoneService: Literal["Yes", "No"] = Field(..., description="Whether customer has phone service.")
    MultipleLines: Literal["Yes", "No", "No phone service"] = Field(..., description="Multiple lines status.")
    InternetService: Literal["DSL", "Fiber optic", "No"] = Field(..., description="Internet service provider type.")
    OnlineSecurity: Literal["Yes", "No", "No internet service"] = Field(..., description="Online security add-on.")
    OnlineBackup: Literal["Yes", "No", "No internet service"] = Field(..., description="Online backup add-on.")
    DeviceProtection: Literal["Yes", "No", "No internet service"] = Field(..., description="Device protection add-on.")
    TechSupport: Literal["Yes", "No", "No internet service"] = Field(..., description="Tech support add-on.")
    StreamingTV: Literal["Yes", "No", "No internet service"] = Field(..., description="Streaming TV add-on.")
    StreamingMovies: Literal["Yes", "No", "No internet service"] = Field(..., description="Streaming movies add-on.")
    Contract: Literal["Month-to-month", "One year", "Two year"] = Field(..., description="Subscription contract term.")
    PaperlessBilling: Literal["Yes", "No"] = Field(..., description="Whether paperless billing is enabled.")
    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ] = Field(..., description="Customer payment method.")
    MonthlyCharges: float = Field(..., ge=0.0, description="Current monthly charge ($).")
    TotalCharges: Optional[float] = Field(
        default=None,
        ge=0.0,
        description="Cumulative charges to date ($). Optional for brand-new customers.",
    )


class ChurnPredictionResponse(BaseModel):
    """Prediction response returned for a single customer."""

    churn_probability: float = Field(..., ge=0.0, le=1.0, description="Predicted probability of churn.")
    churn_prediction: int = Field(..., description="Binary churn prediction (1 = likely to churn, 0 = retain).")
    will_churn: bool = Field(..., description="Boolean churn flag using the business-optimal threshold.")
    threshold_used: float = Field(..., description="Decision threshold optimized for net retention value.")
    risk_tier: Literal["Low", "Medium", "High"] = Field(..., description="Actionable retention risk tier.")
    recommended_action: str = Field(..., description="Suggested retention action for customer success teams.")
    model_name: str = Field(..., description="Name of the deployed classification model.")


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing a list of customers."""

    customers: List[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchPredictionResponse(BaseModel):
    """Batch prediction response containing per-customer results and aggregate summary."""

    count: int
    predicted_churners: int
    predictions: List[ChurnPredictionResponse]


class HealthResponse(BaseModel):
    """API health status payload."""

    status: str
    model_loaded: bool
    model_name: Optional[str] = None
    threshold: Optional[float] = None


class ModelInfoResponse(BaseModel):
    """Deployed model metadata and evaluation benchmark summary."""

    selected_model: str
    optimal_threshold: float
    trained_at: str
    selected_model_metrics: Dict[str, Any]
    candidates: List[Dict[str, Any]]
