"""Model evaluation, business-impact scoring, and threshold optimization."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any, Dict, Tuple

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.config import BUSINESS_ASSUMPTIONS, BusinessAssumptions


def compute_business_impact(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    assumptions: BusinessAssumptions = BUSINESS_ASSUMPTIONS,
) -> Dict[str, float]:
    """Calculate financial impact of churn retention targeting vs. no intervention.

    Every predicted churner receives a retention offer costing ``retention_offer_cost``.
    Each true churner targeted (TP) generates an expected gross save of
    ``customer_lifetime_value * retention_success_rate``.
    Baseline ("do nothing") has net retention value = $0 and loses
    ``total_churners * customer_lifetime_value`` in unmitigated churn.

    Returns:
        Dictionary with confusion counts, campaign cost, gross revenue saved,
        net retention value (primary business metric), and ROI percentage.
    """
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    targeted_customers = int(tp + fp)
    campaign_cost = targeted_customers * assumptions.retention_offer_cost
    gross_revenue_saved = float(tp) * assumptions.expected_save_value
    net_retention_value = gross_revenue_saved - campaign_cost
    roi_pct = (net_retention_value / campaign_cost * 100.0) if campaign_cost > 0 else 0.0

    return {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "targeted_customers": targeted_customers,
        "campaign_cost": round(campaign_cost, 2),
        "gross_revenue_saved": round(gross_revenue_saved, 2),
        "net_retention_value": round(net_retention_value, 2),
        "roi_pct": round(roi_pct, 2),
    }


def find_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    assumptions: BusinessAssumptions = BUSINESS_ASSUMPTIONS,
    min_threshold: float = 0.10,
    max_threshold: float = 0.90,
    step: float = 0.01,
) -> Tuple[float, float]:
    """Find the probability threshold that maximizes Net Retention Value.

    Should be run on out-of-fold validation predictions to avoid overfitting
    the decision threshold to the test set.
    """
    thresholds = np.arange(min_threshold, max_threshold + step / 2.0, step)
    best_threshold = 0.50
    best_net_value = float("-inf")

    for threshold in thresholds:
        y_pred = (y_prob >= threshold).astype(int)
        impact = compute_business_impact(y_true, y_pred, assumptions=assumptions)
        net_val = impact["net_retention_value"]
        if net_val > best_net_value:
            best_net_value = net_val
            best_threshold = float(round(threshold, 2))

    return best_threshold, round(best_net_value, 2)


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.50,
    assumptions: BusinessAssumptions = BUSINESS_ASSUMPTIONS,
) -> Dict[str, Any]:
    """Compute ML discrimination, calibration, classification, and business metrics."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob_arr >= threshold).astype(int)

    business_metrics = compute_business_impact(y_true_arr, y_pred, assumptions=assumptions)

    # Also compute value per 1,000 customers so metrics scale cleanly across split sizes
    n_samples = len(y_true_arr)
    net_value_per_1000 = (
        business_metrics["net_retention_value"] / n_samples * 1000.0 if n_samples > 0 else 0.0
    )

    return {
        "threshold": round(float(threshold), 4),
        "roc_auc": round(float(roc_auc_score(y_true_arr, y_prob_arr)), 4),
        "pr_auc": round(float(average_precision_score(y_true_arr, y_prob_arr)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "brier_score": round(float(brier_score_loss(y_true_arr, y_prob_arr)), 4),
        "net_value_per_1000_customers": round(net_value_per_1000, 2),
        "business_impact": business_metrics,
        "business_assumptions": asdict(assumptions),
    }


def assign_risk_tier(probability: float, threshold: float) -> Tuple[str, str]:
    """Map predicted churn probability to an actionable business risk tier."""
    high_cutoff = max(threshold + 0.20, 0.70)
    if probability >= high_cutoff:
        return (
            "High",
            "Immediate outreach: offer annual contract discount or dedicated support check-in.",
        )
    if probability >= threshold:
        return (
            "Medium",
            "Targeted retention campaign: send loyalty credit or bundled add-on promotion.",
        )
    return (
        "Low",
        "No immediate intervention required; maintain standard engagement.",
    )
