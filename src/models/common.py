"""Shared training utilities: imbalance handling, metrics, model zoo, threshold selection."""
from __future__ import annotations
import json
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from src.config import ARTIFACT_DIR, SEED


def make_models(pos_weight: float):
    """XGBoost + LightGBM, both with class-imbalance handling via class weights."""
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    return {
        "xgboost": XGBClassifier(n_estimators=400, max_depth=5, learning_rate=0.05, subsample=0.8,
                                 colsample_bytree=0.8, scale_pos_weight=pos_weight, eval_metric="aucpr",
                                 tree_method="hist", random_state=SEED, n_jobs=-1),
        "lightgbm": LGBMClassifier(n_estimators=400, num_leaves=31, learning_rate=0.05, subsample=0.8,
                                   colsample_bytree=0.8, scale_pos_weight=pos_weight, random_state=SEED,
                                   n_jobs=-1, verbose=-1),
    }


def best_f1_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[np.argmax(f1)])


def evaluate(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "precision": float(precision_score(y, yhat, zero_division=0)),
            "recall": float(recall_score(y, yhat)), "f1": float(f1_score(y, yhat)),
            "threshold": float(thr), "positives": int(y.sum()), "n": int(len(y))}


def update_metrics(key: str, value: dict):
    path = ARTIFACT_DIR / "metrics.json"
    cur = json.loads(path.read_text()) if path.exists() else {}
    cur[key] = value
    path.write_text(json.dumps(cur, indent=2))
