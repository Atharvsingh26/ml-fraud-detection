"""Command-line interface for training, evaluation, and sample transaction scoring.

Usage:
    python3 cli.py
    python3 cli.py --threshold 0.45 --model "Random Forest"
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.fraud import (
    DEFAULT_THRESHOLD,
    SAMPLE_SCENARIOS,
    FraudDetectionEngine,
    ensure_dataset,
    to_html_alert_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ML-Based Fraud Detection System evaluation.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Alert threshold in [0.1, 0.95].")
    parser.add_argument("--model", type=str, default=None, help="Model name to use for sample scoring.")
    parser.add_argument("--export-html", type=Path, default=None, help="Optional path to save HTML alert report.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    dataset_path = ensure_dataset()
    df = pd.read_csv(dataset_path)
    engine = FraudDetectionEngine(df=df, random_state=42)

    si = engine.split_info
    selected_model = args.model if args.model in engine.metrics else engine.best_model_name

    print("=" * 80)
    print("ML-BASED FRAUD DETECTION SYSTEM - EVALUATION SUMMARY")
    print("=" * 80)
    print(
        f"Dataset: {dataset_path.name} | Rows: {si['total']:,} | "
        f"Fraud: {si['fraud_total']} ({si['fraud_total'] / si['total'] * 100:.2f}%) | "
        f"Split: {si['train']:,} train / {si['test']:,} test"
    )
    print(f"Selected Model: {selected_model} (Best by PR-AUC: {engine.best_model_name})\n")

    header = f"{'Model':<22} {'PR-AUC':>8} {'ROC-AUC':>8} {'F1':>8} {'Prec':>8} {'Recall':>8} {'Spec':>8} {'Acc':>8}"
    print(header)
    print("-" * len(header))
    for m in engine.metrics.values():
        marker = "*" if m.model_name == engine.best_model_name else " "
        print(
            f"{m.model_name + marker:<22} {m.pr_auc:>8.4f} {m.roc_auc:>8.4f} "
            f"{m.f1:>8.4f} {m.precision:>8.4f} {m.recall:>8.4f} {m.specificity:>8.4f} {m.accuracy:>8.4f}"
        )

    best = engine.metrics[engine.best_model_name]
    tn, fp = best.confusion_matrix[0]
    fn, tp = best.confusion_matrix[1]
    print(f"\nHoldout Confusion Matrix ({best.model_name}, n={si['test']}): TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    print("Top 5 Feature Importances:")
    for feat, imp in list(best.feature_importances.items())[:5]:
        print(f"  - {feat:<26}: {imp * 100:5.2f}%")

    print(f"\nSample Transaction Assessments (threshold = {args.threshold * 100:.0f}%):")
    print("-" * 80)
    for label, tx in SAMPLE_SCENARIOS.items():
        result = engine.score_transaction(tx, threshold=args.threshold, model_name=selected_model)
        print(f"[{label}] -> Risk: {result.risk_score:5.1f}% | {result.risk_tier}")
        print(f"  Scores : {result.model_scores}")
        print(f"  Reason : {result.risk_factors[0]}")

    if args.export_html is not None:
        scored = engine.score_dataframe(df, threshold=args.threshold, model_name=selected_model)
        html_out = to_html_alert_report(scored, engine.metrics, selected_model, args.threshold)
        args.export_html.parent.mkdir(parents=True, exist_ok=True)
        args.export_html.write_text(html_out, encoding="utf-8")
        print(f"\nSaved HTML alert report to {args.export_html}")


if __name__ == "__main__":
    main()
