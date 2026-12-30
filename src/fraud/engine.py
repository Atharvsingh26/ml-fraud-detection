"""Model training, evaluation, real-time scoring, and risk explanation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import (
    CATEGORICAL_FEATURES,
    CRITICAL_THRESHOLD_PCT,
    DEFAULT_THRESHOLD,
    FEATURE_COLUMNS,
    MONITOR_THRESHOLD_PCT,
    NUMERIC_FEATURES,
)
from .dataset import ensure_dataset


@dataclass
class ModelMetrics:
    model_name: str
    model_type: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    specificity: float
    roc_auc: float
    pr_auc: float
    cv_f1_mean: float | None
    cv_f1_std: float | None
    confusion_matrix: list[list[int]]
    fpr: list[float]
    tpr: list[float]
    pr_precision: list[float]
    pr_recall: list[float]
    feature_importances: dict[str, float] = field(default_factory=dict)


@dataclass
class TransactionAssessment:
    risk_score: float
    risk_tier: str
    recommended_action: str
    model_scores: dict[str, float]
    risk_factors: list[str]
    is_flagged: bool


def classify_risk_tier(score_pct: float, threshold_pct: float) -> tuple[str, str]:
    """Map a risk percentage and active alert threshold to an operational tier."""
    if score_pct >= CRITICAL_THRESHOLD_PCT:
        return "CRITICAL - Block", "Block transaction and notify cardholder and Fraud Operations."
    if score_pct >= threshold_pct:
        return "HIGH - Step-Up OTP", "Hold settlement and request OTP / multi-factor verification."
    if score_pct >= MONITOR_THRESHOLD_PCT:
        return "MEDIUM - Monitor", "Approve provisionally and log for velocity monitoring."
    return "LOW - Approve", "Approve transaction normally."


def explain_transaction(tx: dict[str, Any]) -> list[str]:
    """Return rule-based risk indicators explaining why a transaction stands out."""
    reasons: list[str] = []
    amount = float(tx.get("amount_usd", 0.0))
    ratio = float(tx.get("amount_vs_user_avg_ratio", 1.0))
    dist = float(tx.get("distance_from_home_km", 0.0))
    vel = int(tx.get("tx_count_last_1h", 1))
    risk = float(tx.get("country_risk_score", 0.0))
    trust = float(tx.get("device_trust_score", 1.0))
    hour = int(tx.get("hour_of_day", 12))
    card_present = int(tx.get("card_present", 1))
    category = str(tx.get("merchant_category", ""))

    if ratio >= 2.5:
        reasons.append(f"Spend spike: {ratio:.1f}x above user average (${amount:,.2f}).")
    elif amount >= 800:
        reasons.append(f"High transaction amount (${amount:,.2f}).")
    if dist >= 300:
        reasons.append(f"Distance from home location: {dist:,.0f} km.")
    if vel >= 4:
        reasons.append(f"Velocity spike: {vel} transactions within the last hour.")
    if risk >= 0.55:
        reasons.append(f"Elevated country corridor risk score ({risk:.2f}).")
    if trust <= 0.40:
        reasons.append(f"Low device trust score ({trust:.2f}).")
    if card_present == 0 and hour in {0, 1, 2, 3, 4, 23}:
        reasons.append(f"Card-not-present transaction during late-night hours ({hour:02d}:00).")
    if category in {"Crypto_Exchange", "Luxury_Goods"}:
        reasons.append(f"High-risk merchant category: {category.replace('_', ' ')}.")

    if not reasons:
        reasons.append("No anomalous amount, velocity, device, or location signals detected.")
    return reasons


class FraudDetectionEngine:
    """Trains and serves Random Forest, Logistic Regression, and Isolation Forest models."""

    def __init__(self, df: pd.DataFrame | None = None, random_state: int = 42) -> None:
        if df is None:
            df = pd.read_csv(ensure_dataset())
        self.random_state = random_state
        self.df = df.copy()
        self.feature_cols = list(FEATURE_COLUMNS)
        self.preprocessor: ColumnTransformer | None = None
        self.feature_names: list[str] = []
        self.models: dict[str, Any] = {}
        self.metrics: dict[str, ModelMetrics] = {}
        self.best_model_name: str = ""
        self.split_info: dict[str, int] = {}
        self._iso_center: float = 0.0
        self._iso_scale: float = 1.0
        self._fit_all()

    def _iso_proba(self, raw_decision: np.ndarray) -> np.ndarray:
        """Convert IsolationForest decision_function scores to calibrated [0, 1] probabilities."""
        z = -(raw_decision - self._iso_center) / (self._iso_scale or 1.0)
        return 1.0 / (1.0 + np.exp(-np.clip(z, -20.0, 20.0)))

    def _fit_all(self) -> None:
        X = self.df[self.feature_cols]
        y = self.df["is_fraud"].astype(int).to_numpy()

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=0.20, stratify=y, random_state=self.random_state
        )
        self.split_info = {
            "total": int(len(self.df)),
            "train": int(len(X_train_raw)),
            "test": int(len(X_test_raw)),
            "fraud_total": int(y.sum()),
            "fraud_train": int(y_train.sum()),
            "fraud_test": int(y_test.sum()),
        }

        self.preprocessor = ColumnTransformer(
            transformers=[
                ("num", StandardScaler(), NUMERIC_FEATURES),
                ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
            ]
        )
        X_train = self.preprocessor.fit_transform(X_train_raw)
        X_test = self.preprocessor.transform(X_test_raw)

        cat_encoder: OneHotEncoder = self.preprocessor.named_transformers_["cat"]
        self.feature_names = NUMERIC_FEATURES + list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        contamination = float(np.clip(y_train.mean(), 0.005, 0.25))

        rf = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        rf_cv = cross_val_score(rf, X_train, y_train, cv=cv, scoring="f1")
        rf.fit(X_train, y_train)
        rf_prob = rf.predict_proba(X_test)[:, 1]
        self.models["Random Forest"] = rf
        self.metrics["Random Forest"] = self._evaluate(
            "Random Forest",
            "Supervised",
            y_test,
            (rf_prob >= DEFAULT_THRESHOLD).astype(int),
            rf_prob,
            cv_mean=float(np.mean(rf_cv)),
            cv_std=float(np.std(rf_cv)),
            importances=self._normalize_importances(rf.feature_importances_),
        )

        lr = LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=self.random_state,
        )
        lr_cv = cross_val_score(lr, X_train, y_train, cv=cv, scoring="f1")
        lr.fit(X_train, y_train)
        lr_prob = lr.predict_proba(X_test)[:, 1]
        self.models["Logistic Regression"] = lr
        self.metrics["Logistic Regression"] = self._evaluate(
            "Logistic Regression",
            "Supervised",
            y_test,
            (lr_prob >= DEFAULT_THRESHOLD).astype(int),
            lr_prob,
            cv_mean=float(np.mean(lr_cv)),
            cv_std=float(np.std(lr_cv)),
            importances=self._normalize_importances(np.abs(lr.coef_[0])),
        )

        iso = IsolationForest(
            n_estimators=150,
            contamination=contamination,
            random_state=self.random_state,
            n_jobs=-1,
        )
        iso.fit(X_train)
        train_dec = iso.decision_function(X_train)
        self._iso_center = 0.0
        self._iso_scale = max(0.03, float(np.std(train_dec)) * 0.65)
        iso_prob = self._iso_proba(iso.decision_function(X_test))
        self.models["Isolation Forest"] = iso
        self.metrics["Isolation Forest"] = self._evaluate(
            "Isolation Forest",
            "Unsupervised",
            y_test,
            (iso.predict(X_test) == -1).astype(int),
            iso_prob,
            cv_mean=None,
            cv_std=None,
            importances={},
        )

        self.best_model_name = max(
            self.metrics,
            key=lambda k: (self.metrics[k].pr_auc, self.metrics[k].roc_auc),
        )

    def _normalize_importances(self, values: np.ndarray) -> dict[str, float]:
        total = float(np.sum(values)) or 1.0
        ranked = sorted(
            ((self.feature_names[i], round(float(values[i] / total), 4)) for i in range(len(self.feature_names))),
            key=lambda item: item[1],
            reverse=True,
        )
        return dict(ranked)

    def _evaluate(
        self,
        name: str,
        model_type: str,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: np.ndarray,
        cv_mean: float | None,
        cv_std: float | None,
        importances: dict[str, float],
    ) -> ModelMetrics:
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        pr_p, pr_r, _ = precision_recall_curve(y_true, y_prob)

        step_roc = max(1, len(fpr) // 160)
        step_pr = max(1, len(pr_p) // 160)

        return ModelMetrics(
            model_name=name,
            model_type=model_type,
            accuracy=round(float(accuracy_score(y_true, y_pred)), 4),
            precision=round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
            recall=round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
            f1=round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
            specificity=round(specificity, 4),
            roc_auc=round(float(roc_auc_score(y_true, y_prob)), 4),
            pr_auc=round(float(average_precision_score(y_true, y_prob)), 4),
            cv_f1_mean=round(cv_mean, 4) if cv_mean is not None else None,
            cv_f1_std=round(cv_std, 4) if cv_std is not None else None,
            confusion_matrix=cm.tolist(),
            fpr=[round(float(v), 4) for v in fpr[::step_roc]],
            tpr=[round(float(v), 4) for v in tpr[::step_roc]],
            pr_precision=[round(float(v), 4) for v in pr_p[::step_pr]],
            pr_recall=[round(float(v), 4) for v in pr_r[::step_pr]],
            feature_importances=importances,
        )

    def _predict_all_probas(self, X_mat: np.ndarray) -> dict[str, np.ndarray]:
        probas: dict[str, np.ndarray] = {}
        for name, model in self.models.items():
            if name == "Isolation Forest":
                probas[name] = self._iso_proba(model.decision_function(X_mat))
            else:
                probas[name] = model.predict_proba(X_mat)[:, 1]
        return probas

    def score_transaction(
        self,
        tx: dict[str, Any],
        threshold: float = DEFAULT_THRESHOLD,
        model_name: str | None = None,
    ) -> TransactionAssessment:
        """Score a single transaction across all models and return an actionable assessment."""
        assert self.preprocessor is not None
        row_df = pd.DataFrame([{col: tx[col] for col in self.feature_cols}])
        all_p = self._predict_all_probas(self.preprocessor.transform(row_df))
        active = model_name if model_name in all_p else self.best_model_name
        score_pct = round(float(all_p[active][0] * 100.0), 1)
        thr_pct = threshold * 100.0
        tier, action = classify_risk_tier(score_pct, thr_pct)

        return TransactionAssessment(
            risk_score=score_pct,
            risk_tier=tier,
            recommended_action=action,
            model_scores={k: round(float(v[0] * 100.0), 1) for k, v in all_p.items()},
            risk_factors=explain_transaction(tx),
            is_flagged=bool(score_pct >= thr_pct),
        )

    def score_dataframe(
        self,
        df: pd.DataFrame,
        threshold: float = DEFAULT_THRESHOLD,
        model_name: str | None = None,
    ) -> pd.DataFrame:
        """Batch-score a transaction DataFrame sorted from highest to lowest risk."""
        assert self.preprocessor is not None
        out = df.copy()
        all_p = self._predict_all_probas(self.preprocessor.transform(out[self.feature_cols]))
        active = model_name if model_name in all_p else self.best_model_name
        scores_pct = np.round(all_p[active] * 100.0, 1)
        thr_pct = threshold * 100.0

        out["risk_score"] = scores_pct
        out["predicted_fraud"] = (scores_pct >= thr_pct).astype(int)
        out["risk_tier"] = [classify_risk_tier(float(s), thr_pct)[0] for s in scores_pct]
        out["top_risk_reason"] = [
            explain_transaction(row)[0]
            for row in out[self.feature_cols].to_dict(orient="records")
        ]
        return out.sort_values("risk_score", ascending=False).reset_index(drop=True)
