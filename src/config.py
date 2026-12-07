"""Central configuration for the customer churn prediction pipeline."""

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ARTIFACTS_DIR = BASE_DIR / "artifacts"
REPORTS_DIR = BASE_DIR / "reports"

DEFAULT_DATASET_PATH = DATA_DIR / "telco_churn.csv"
MODEL_ARTIFACT_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METADATA_ARTIFACT_PATH = ARTIFACTS_DIR / "model_metadata.json"
EVALUATION_REPORT_PATH = REPORTS_DIR / "model_evaluation.json"
EVALUATION_SUMMARY_PATH = REPORTS_DIR / "evaluation_summary.md"

TELCO_DATASET_URLS = [
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv",
    "https://raw.githubusercontent.com/blastchar/telco-customer-churn/master/WA_Fn-UseC_-Telco-Customer-Churn.csv",
]

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

TARGET_COLUMN = "Churn"
ID_COLUMNS = ["customerID"]

RAW_NUMERIC_FEATURES = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]

RAW_CATEGORICAL_FEATURES = [
    "gender",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

ADDON_SERVICE_COLUMNS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

SUPPORT_SERVICE_COLUMNS = ["OnlineSecurity", "TechSupport"]

ENGINEERED_NUMERIC_FEATURES = [
    "avg_monthly_spend",
    "charge_ratio",
    "service_count",
    "has_auto_payment",
    "support_service_ratio",
]

ENGINEERED_CATEGORICAL_FEATURES = ["tenure_group"]

ALL_NUMERIC_FEATURES = RAW_NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES
ALL_CATEGORICAL_FEATURES = RAW_CATEGORICAL_FEATURES + ENGINEERED_CATEGORICAL_FEATURES


@dataclass(frozen=True)
class BusinessAssumptions:
    """Financial assumptions for threshold tuning and business-impact model selection.

    Attributes:
        customer_lifetime_value: Net revenue retained when a churning customer is saved ($).
        retention_offer_cost: Cost of outreach/incentive per customer flagged as churn risk ($).
        retention_success_rate: Probability that an intervention saves an actual churner.
    """

    customer_lifetime_value: float = 500.0
    retention_offer_cost: float = 50.0
    retention_success_rate: float = 0.45

    @property
    def expected_save_value(self) -> float:
        """Expected gross revenue saved per correctly targeted churner."""
        return self.customer_lifetime_value * self.retention_success_rate


BUSINESS_ASSUMPTIONS = BusinessAssumptions()
