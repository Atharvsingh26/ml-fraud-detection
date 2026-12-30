"""Automated unit, evaluation, CLI, and Streamlit smoke tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.fraud import (
    SAMPLE_SCENARIOS,
    FraudDetectionEngine,
    classify_risk_tier,
    explain_transaction,
    generate_transactions,
    to_csv_bytes,
    to_html_alert_report,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dataset_generation() -> None:
    df = generate_transactions(n_samples=2000, fraud_rate=0.025, random_state=7)
    assert len(df) == 2000
    assert 40 <= int(df["is_fraud"].sum()) <= 60
    assert int(df.isna().sum().sum()) == 0


def test_engine_training_and_metrics() -> None:
    df = generate_transactions(n_samples=5000, fraud_rate=0.025, random_state=42)
    engine = FraudDetectionEngine(df=df, random_state=42)
    assert set(engine.metrics.keys()) == {"Random Forest", "Logistic Regression", "Isolation Forest"}
    best = engine.metrics[engine.best_model_name]
    assert best.roc_auc >= 0.90
    assert best.pr_auc >= 0.70
    assert len(best.confusion_matrix) == 2


def test_tier_classification_and_explainability() -> None:
    assert classify_risk_tier(85.0, 50.0)[0] == "CRITICAL - Block"
    assert classify_risk_tier(60.0, 50.0)[0] == "HIGH - Step-Up OTP"
    assert classify_risk_tier(30.0, 50.0)[0] == "MEDIUM - Monitor"
    assert classify_risk_tier(10.0, 50.0)[0] == "LOW - Approve"

    legit_reasons = explain_transaction(SAMPLE_SCENARIOS["Normal Local Grocery"])
    fraud_reasons = explain_transaction(SAMPLE_SCENARIOS["Foreign Impossible-Travel Burst"])
    assert len(legit_reasons) == 1
    assert len(fraud_reasons) >= 4


def test_single_and_batch_scoring_and_reports() -> None:
    df = generate_transactions(n_samples=5000, fraud_rate=0.025, random_state=42)
    engine = FraudDetectionEngine(df=df, random_state=42)

    a_legit = engine.score_transaction(SAMPLE_SCENARIOS["Normal Local Grocery"], threshold=0.50)
    a_fraud = engine.score_transaction(SAMPLE_SCENARIOS["Foreign Impossible-Travel Burst"], threshold=0.50)

    assert a_fraud.risk_score > a_legit.risk_score + 50.0
    assert a_fraud.is_flagged is True
    assert a_legit.is_flagged is False

    scored = engine.score_dataframe(df.head(200), threshold=0.50)
    assert {"risk_score", "predicted_fraud", "risk_tier", "top_risk_reason"}.issubset(scored.columns)
    assert b"risk_score" in to_csv_bytes(scored)

    html_out = to_html_alert_report(scored, engine.metrics, engine.best_model_name, 0.50)
    assert "ML-Based Fraud Detection System" in html_out


def test_cli_runs_cleanly() -> None:
    proc = subprocess.run(
        [sys.executable, "cli.py"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "ML-BASED FRAUD DETECTION SYSTEM" in proc.stdout
    assert "Random Forest*" in proc.stdout


def test_streamlit_app_smoke() -> None:
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=45)
    at.run()
    assert not at.exception, f"Streamlit app raised exception: {at.exception}"
