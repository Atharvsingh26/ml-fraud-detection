"""Public package interface for the ML-Based Fraud Detection System."""

from .config import (
    CATEGORICAL_FEATURES,
    CHANNELS,
    DEFAULT_DATASET_PATH,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    MERCHANT_CATEGORIES,
    NUMERIC_FEATURES,
    RISK_TIERS,
    SAMPLE_SCENARIOS,
)
from .dataset import ensure_dataset, generate_transactions
from .engine import (
    FraudDetectionEngine,
    ModelMetrics,
    TransactionAssessment,
    classify_risk_tier,
    explain_transaction,
)
from .reporting import to_csv_bytes, to_html_alert_report

__all__ = [
    "CATEGORICAL_FEATURES",
    "CHANNELS",
    "DEFAULT_DATASET_PATH",
    "DEFAULT_THRESHOLD",
    "FEATURE_COLUMNS",
    "MERCHANT_CATEGORIES",
    "NUMERIC_FEATURES",
    "RISK_TIERS",
    "SAMPLE_SCENARIOS",
    "FraudDetectionEngine",
    "ModelMetrics",
    "TransactionAssessment",
    "classify_risk_tier",
    "ensure_dataset",
    "explain_transaction",
    "generate_transactions",
    "to_csv_bytes",
    "to_html_alert_report",
]
