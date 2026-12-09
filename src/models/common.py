"""Shared training utilities: imbalance handling, metrics, model zoo, threshold selection."""
from __future__ import annotations
import json
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from src.config import ARTIFACT_DIR, SEED


def make_models(pos_weight: float):
    """Return XGBoost and LightGBM classifiers with imbalance weighting."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier

    return {
        "xgboost": XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
            tree_method="hist", random_state=SEED, n_jobs=-1,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8,
            colsample_bytree=0.8, scale_pos_weight=pos_weight, random_state=SEED,
            n_jobs=-1, verbose=-1,
        ),
    }


def _validate_binary_labels(y, split_name="dataset"):
    labels = np.unique(np.asarray(y))
    if len(labels) != 2:
        raise ValueError(
            f"{split_name} must contain both target classes; found {labels.tolist()}."
        )


def best_f1_threshold(y, p):
    """Choose a probability threshold using validation labels only."""
    _validate_binary_labels(y, "Threshold-selection data")
    probabilities = np.asarray(p, dtype=float)
    if len(probabilities) != len(y) or not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities must be finite and match the label count.")

    precision, recall, thresholds = precision_recall_curve(y, probabilities)
    if thresholds.size == 0:
        raise ValueError("Cannot select a threshold: no candidate thresholds were produced.")
    f1 = 2 * precision[:-1] * recall[:-1] / np.clip(
        precision[:-1] + recall[:-1], 1e-9, None
    )
    return float(thresholds[int(np.argmax(f1))])


def evaluate(y, p, threshold):
    """Evaluate one final prediction set at a previously selected threshold."""
    _validate_binary_labels(y, "Evaluation data")
    probabilities = np.asarray(p, dtype=float)
    if len(probabilities) != len(y) or not np.isfinite(probabilities).all():
        raise ValueError("Predicted probabilities must be finite and match the label count.")

    predictions = (probabilities >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y, probabilities)),
        "pr_auc": float(average_precision_score(y, probabilities)),
        "precision": float(precision_score(y, predictions, zero_division=0)),
        "recall": float(recall_score(y, predictions, zero_division=0)),
        "f1": float(f1_score(y, predictions, zero_division=0)),
        "threshold": float(threshold),
        "positives": int(np.asarray(y).sum()),
        "n": int(len(y)),
    }


def update_metrics(key: str, value: dict):
    path = ARTIFACT_DIR / "metrics.json"
    current = json.loads(path.read_text()) if path.exists() else {}
    current[key] = value
    path.write_text(json.dumps(current, indent=2))
