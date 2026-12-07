"""FastAPI REST service exposing the trained customer churn prediction pipeline."""

from __future__ import annotations

from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Any, Dict, List

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException

from src.config import METADATA_ARTIFACT_PATH, MODEL_ARTIFACT_PATH
from src.data import clean_raw_dataframe
from src.evaluation import assign_risk_tier
from src.schemas import (
    BatchPredictionRequest,
    BatchPredictionResponse,
    ChurnPredictionResponse,
    CustomerFeatures,
    HealthResponse,
    ModelInfoResponse,
)


class ModelRegistry:
    """In-memory holder for the loaded Scikit-learn pipeline and metadata."""

    def __init__(self) -> None:
        self.pipeline: Any = None
        self.model_name: str | None = None
        self.threshold: float = 0.50
        self.metadata: Dict[str, Any] | None = None

    def load(
        self,
        model_path: Path = MODEL_ARTIFACT_PATH,
        metadata_path: Path = METADATA_ARTIFACT_PATH,
    ) -> None:
        """Load trained pipeline artifact and optional evaluation metadata."""
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained model artifact not found at '{model_path}'. Run 'python -m src.train' first."
            )

        bundle = joblib.load(model_path)
        self.pipeline = bundle["pipeline"]
        self.model_name = bundle["model_name"]
        self.threshold = float(bundle["threshold"])

        if metadata_path.exists():
            self.metadata = json.loads(metadata_path.read_text(encoding="utf-8"))


registry = ModelRegistry()


def create_app(
    model_path: Path = MODEL_ARTIFACT_PATH,
    metadata_path: Path = METADATA_ARTIFACT_PATH,
) -> FastAPI:
    """Application factory creating the FastAPI service with lifespan artifact loading."""

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        if model_path.exists():
            registry.load(model_path=model_path, metadata_path=metadata_path)
        yield

    application = FastAPI(
        title="Customer Churn Prediction API",
        description=(
            "Production REST API serving a Scikit-learn customer churn pipeline with "
            "automated feature engineering, one-hot encoding, scaling, and business-optimized "
            "decision thresholding."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    def _score_customers(records: List[CustomerFeatures]) -> List[ChurnPredictionResponse]:
        if registry.pipeline is None:
            raise HTTPException(
                status_code=503,
                detail="Model artifact is not loaded. Run 'python -m src.train' to train and export the model.",
            )

        raw_df = pd.DataFrame([record.model_dump() for record in records])
        cleaned_df = clean_raw_dataframe(raw_df, require_target=False)
        probabilities = registry.pipeline.predict_proba(cleaned_df)[:, 1]

        responses: List[ChurnPredictionResponse] = []
        for prob in probabilities:
            prob_float = round(float(prob), 6)
            prediction = int(prob_float >= registry.threshold)
            risk_tier, action = assign_risk_tier(prob_float, registry.threshold)
            responses.append(
                ChurnPredictionResponse(
                    churn_probability=prob_float,
                    churn_prediction=prediction,
                    will_churn=bool(prediction),
                    threshold_used=registry.threshold,
                    risk_tier=risk_tier,  # type: ignore[arg-type]
                    recommended_action=action,
                    model_name=registry.model_name or "unknown",
                )
            )
        return responses

    @application.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health_check() -> HealthResponse:
        """Check API readiness and verify whether a trained model artifact is loaded."""
        return HealthResponse(
            status="healthy" if registry.pipeline is not None else "degraded",
            model_loaded=registry.pipeline is not None,
            model_name=registry.model_name,
            threshold=registry.threshold if registry.pipeline is not None else None,
        )

    @application.get("/model-info", response_model=ModelInfoResponse, tags=["Model"])
    def get_model_info() -> ModelInfoResponse:
        """Return evaluation metrics, candidate benchmarks, and business-impact threshold."""
        if registry.metadata is None:
            raise HTTPException(status_code=404, detail="Model metadata is not available.")
        return ModelInfoResponse(
            selected_model=registry.metadata["selected_model"],
            optimal_threshold=registry.metadata["optimal_threshold"],
            trained_at=registry.metadata["trained_at"],
            selected_model_metrics=registry.metadata["selected_model_metrics"],
            candidates=registry.metadata["candidates"],
        )

    @application.post("/predict", response_model=ChurnPredictionResponse, tags=["Prediction"])
    def predict_churn(customer: CustomerFeatures) -> ChurnPredictionResponse:
        """Predict churn probability and binary classification for a single customer."""
        return _score_customers([customer])[0]

    @application.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Prediction"])
    def predict_churn_batch(payload: BatchPredictionRequest) -> BatchPredictionResponse:
        """Predict churn probabilities and binary classifications for multiple customers."""
        predictions = _score_customers(payload.customers)
        predicted_churners = sum(item.churn_prediction for item in predictions)
        return BatchPredictionResponse(
            count=len(predictions),
            predicted_churners=predicted_churners,
            predictions=predictions,
        )

    return application


app = create_app()
