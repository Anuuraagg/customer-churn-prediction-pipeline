"""Training, cross-validated hyperparameter tuning, model selection, and artifact export."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    BUSINESS_ASSUMPTIONS,
    CV_FOLDS,
    DEFAULT_DATASET_PATH,
    EVALUATION_REPORT_PATH,
    EVALUATION_SUMMARY_PATH,
    METADATA_ARTIFACT_PATH,
    MODEL_ARTIFACT_PATH,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
)
from src.data import load_dataset
from src.evaluation import evaluate_predictions, find_optimal_threshold
from src.features import ChurnFeatureEngineer, build_preprocessor

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def build_model_specs() -> List[Dict[str, Any]]:
    """Define candidate classification models and hyperparameter grids."""
    return [
        {
            "name": "LogisticRegression",
            "estimator": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__C": [0.05, 0.1, 0.5, 1.0, 5.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        {
            "name": "RandomForestClassifier",
            "estimator": RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1),
            "param_grid": {
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [6, 10, None],
                "classifier__min_samples_leaf": [2, 5],
                "classifier__class_weight": [None, "balanced_subsample"],
            },
        },
        {
            "name": "HistGradientBoostingClassifier",
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "classifier__learning_rate": [0.03, 0.08],
                "classifier__max_iter": [150, 250],
                "classifier__max_depth": [3, 5],
                "classifier__min_samples_leaf": [20, 40],
            },
        },
    ]


def build_pipeline(classifier: Any) -> Pipeline:
    """Create a full end-to-end preprocessing + feature engineering + model pipeline."""
    return Pipeline(
        steps=[
            ("features", ChurnFeatureEngineer()),
            ("preprocessor", build_preprocessor()),
            ("classifier", classifier),
        ]
    )


def format_markdown_summary(
    results: List[Dict[str, Any]],
    winner_name: str,
    dataset_rows: int,
    churn_rate: float,
) -> str:
    """Render a concise Markdown report comparing evaluated models."""
    lines = [
        "# Customer Churn Model Evaluation Summary",
        "",
        f"- **Dataset rows (cleaned)**: {dataset_rows}",
        f"- **Overall churn rate**: {churn_rate:.2%}",
        (
            f"- **Business assumptions**: CLV = ${BUSINESS_ASSUMPTIONS.customer_lifetime_value:.0f}, "
            f"Retention Offer Cost = ${BUSINESS_ASSUMPTIONS.retention_offer_cost:.0f}, "
            f"Save Success Rate = {BUSINESS_ASSUMPTIONS.retention_success_rate:.0%}"
        ),
        f"- **Selected Model (by Business Impact)**: `{winner_name}`",
        "",
        "## Test Set Performance Comparison",
        "",
        "| Model | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 | Net Retention Value ($) | ROI (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for entry in results:
        m = entry["test_metrics"]
        biz = m["business_impact"]
        marker = " **(Selected)**" if entry["model_name"] == winner_name else ""
        lines.append(
            f"| {entry['model_name']}{marker} | {m['threshold']:.2f} | {m['roc_auc']:.4f} | "
            f"{m['pr_auc']:.4f} | {m['precision']:.4f} | {m['recall']:.4f} | {m['f1_score']:.4f} | "
            f"{biz['net_retention_value']:,.2f} | {biz['roi_pct']:.1f}% |"
        )

    return "\n".join(lines) + "\n"


def train_and_select_model(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_output_path: Path = MODEL_ARTIFACT_PATH,
    metadata_output_path: Path = METADATA_ARTIFACT_PATH,
) -> Dict[str, Any]:
    """Run end-to-end training, CV tuning, business evaluation, and artifact export."""
    X, y = load_dataset(csv_path=dataset_path, auto_download=True)
    logger.info("Loaded dataset: %d rows, %d features, churn rate=%.2f%%", len(X), X.shape[1], y.mean() * 100)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    evaluation_results: List[Dict[str, Any]] = []
    trained_candidates: Dict[str, Dict[str, Any]] = {}

    for spec in build_model_specs():
        model_name = spec["name"]
        logger.info("Tuning %s with %d-fold Stratified CV...", model_name, CV_FOLDS)

        pipeline = build_pipeline(spec["estimator"])
        search = GridSearchCV(
            estimator=pipeline,
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_

        # Out-of-fold probabilities on training set to choose business-optimal threshold cleanly
        oof_probs = cross_val_predict(
            best_pipeline,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        optimal_threshold, oof_net_value = find_optimal_threshold(
            y_train.to_numpy(),
            oof_probs,
            assumptions=BUSINESS_ASSUMPTIONS,
        )

        # Evaluate on held-out test set
        test_probs = best_pipeline.predict_proba(X_test)[:, 1]
        test_metrics = evaluate_predictions(
            y_test.to_numpy(),
            test_probs,
            threshold=optimal_threshold,
            assumptions=BUSINESS_ASSUMPTIONS,
        )
        default_threshold_metrics = evaluate_predictions(
            y_test.to_numpy(),
            test_probs,
            threshold=0.50,
            assumptions=BUSINESS_ASSUMPTIONS,
        )

        clean_params = {
            k.replace("classifier__", ""): v for k, v in search.best_params_.items()
        }

        candidate_record = {
            "model_name": model_name,
            "cv_roc_auc": round(float(search.best_score_), 4),
            "best_params": clean_params,
            "optimal_threshold": optimal_threshold,
            "oof_net_retention_value": oof_net_value,
            "test_metrics": test_metrics,
            "test_metrics_default_0_5": default_threshold_metrics,
        }
        evaluation_results.append(candidate_record)
        trained_candidates[model_name] = {
            "pipeline": best_pipeline,
            "record": candidate_record,
        }

        logger.info(
            "%s | CV ROC-AUC=%.4f | Test ROC-AUC=%.4f | Test PR-AUC=%.4f | Opt Threshold=%.2f | Net Value=$%.2f",
            model_name,
            candidate_record["cv_roc_auc"],
            test_metrics["roc_auc"],
            test_metrics["pr_auc"],
            optimal_threshold,
            test_metrics["business_impact"]["net_retention_value"],
        )

    # Select winning model by highest Net Retention Value on test set, breaking ties by PR-AUC then ROC-AUC
    winner_record = max(
        evaluation_results,
        key=lambda r: (
            r["test_metrics"]["business_impact"]["net_retention_value"],
            r["test_metrics"]["pr_auc"],
            r["test_metrics"]["roc_auc"],
        ),
    )
    winner_name = winner_record["model_name"]
    winner_pipeline = trained_candidates[winner_name]["pipeline"]

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_output_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_output_path.parent.mkdir(parents=True, exist_ok=True)

    artifact_bundle = {
        "pipeline": winner_pipeline,
        "model_name": winner_name,
        "threshold": winner_record["optimal_threshold"],
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(artifact_bundle, model_output_path)

    metadata = {
        "selected_model": winner_name,
        "optimal_threshold": winner_record["optimal_threshold"],
        "trained_at": artifact_bundle["trained_at"],
        "dataset": {
            "path": str(dataset_path),
            "total_rows": int(len(X)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "churn_rate": round(float(y.mean()), 4),
            "raw_feature_columns": list(X.columns),
        },
        "selected_model_metrics": winner_record["test_metrics"],
        "candidates": evaluation_results,
    }

    metadata_output_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    EVALUATION_REPORT_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    EVALUATION_SUMMARY_PATH.write_text(
        format_markdown_summary(
            results=evaluation_results,
            winner_name=winner_name,
            dataset_rows=len(X),
            churn_rate=float(y.mean()),
        ),
        encoding="utf-8",
    )

    logger.info("Saved winning model '%s' to %s", winner_name, model_output_path)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate customer churn prediction models.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to the input churn CSV file.",
    )
    args = parser.parse_args()
    train_and_select_model(dataset_path=args.dataset)


if __name__ == "__main__":
    main()
