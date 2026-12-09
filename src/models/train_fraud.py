"""Train fraud detection models without validation/test leakage.

Usage:
  python -m src.models.train_fraud
  python -m src.models.train_fraud --sbert
  python -m src.models.train_fraud --smote
"""
import argparse
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay, average_precision_score

from src.config import ARTIFACT_DIR, DATA_DIR
from src.features.behavioral import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    TEXT_COL,
    build_transaction_frame,
)
from src.features.multimodal import MultimodalFeatureBuilder
from src.models.common import best_f1_threshold, evaluate, make_models, update_metrics


def time_split(df, val=0.15, test=0.15):
    """Split chronologically: oldest rows train, then validation, then test."""
    if not 0 < val < 1 or not 0 < test < 1 or val + test >= 1:
        raise ValueError("val and test must be positive fractions whose sum is below 1.")

    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    train_end = int(n * (1 - val - test))
    val_end = int(n * (1 - test))

    if train_end == 0 or val_end <= train_end or val_end >= n:
        raise ValueError(f"Not enough rows ({n}) for the requested train/validation/test split.")

    return df.iloc[:train_end], df.iloc[train_end:val_end], df.iloc[val_end:]


def _check_binary_split(name, labels):
    """Fail early when a chronological split contains only one target class."""
    classes = set(pd.Series(labels).dropna().unique().tolist())
    if classes != {0, 1}:
        raise ValueError(
            f"{name} must contain both fraud classes (0 and 1); found {sorted(classes)}. "
            "Use more data or adjust the chronological split."
        )


def run(args):
    raw = pd.read_csv(DATA_DIR / "transactions.csv")
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    raw = raw.sort_values("timestamp").reset_index(drop=True)

    # Derive cold-start fallback statistics from the training period only.
    n = len(raw)
    train_end = int(n * 0.70)
    if train_end < 2:
        raise ValueError("At least three transactions are required to train the fraud model.")
    train_amounts = pd.to_numeric(raw.iloc[:train_end]["amount"], errors="coerce")
    fallback_stats = {
        "amount_median": float(train_amounts.median()),
        "amount_std": float(train_amounts.std()),
    }
    if pd.isna(fallback_stats["amount_median"]):
        raise ValueError("Training transactions contain no valid amount values.")
    if pd.isna(fallback_stats["amount_std"]) or fallback_stats["amount_std"] == 0:
        fallback_stats["amount_std"] = 1.0

    df = build_transaction_frame(raw, fallback_stats=fallback_stats)
    tr, va, te = time_split(df)
    y_train = tr["is_fraud"].astype(int).to_numpy()
    y_val = va["is_fraud"].astype(int).to_numpy()
    y_test = te["is_fraud"].astype(int).to_numpy()
    _check_binary_split("Training split", y_train)
    _check_binary_split("Validation split", y_val)
    _check_binary_split("Test split", y_test)

    print(
        f"train={len(tr)} val={len(va)} test={len(te)} "
        f"fraud_rate={df.is_fraud.mean():.3%}"
    )
    base_pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)

    configs = {
        "structured_only": dict(use_tfidf=False, use_sbert=False),
        "multimodal_tfidf": dict(use_tfidf=True, use_sbert=False),
    }
    if args.sbert:
        configs["multimodal_tfidf_sbert"] = dict(use_tfidf=True, use_sbert=True)

    # Candidate selection uses validation PR-AUC only. The test set is untouched here.
    candidates = []
    for config_name, config in configs.items():
        builder = MultimodalFeatureBuilder(
            NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL, **config
        )
        X_train = builder.fit_transform(tr)
        X_val = builder.transform(va)

        y_fit = y_train.copy()
        X_fit = X_train
        if args.smote:
            from imblearn.over_sampling import SMOTE

            X_fit, y_fit = SMOTE(
                sampling_strategy=0.2, random_state=42
            ).fit_resample(X_fit, y_fit)
            model_pos_weight = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1)
        else:
            model_pos_weight = base_pos_weight

        for model_name, model in make_models(model_pos_weight).items():
            model.fit(X_fit, y_fit)
            val_probabilities = model.predict_proba(X_val)[:, 1]
            val_pr_auc = float(average_precision_score(y_val, val_probabilities))
            threshold = best_f1_threshold(y_val, val_probabilities)
            key = f"{config_name}/{model_name}"

            candidates.append({
                "key": key,
                "config_name": config_name,
                "model_name": model_name,
                "builder": builder,
                "model": model,
                "threshold": threshold,
                "validation_pr_auc": val_pr_auc,
            })
            print(
                f"{key:40s} validation PR-AUC={val_pr_auc:.4f} "
                f"threshold={threshold:.4f}"
            )

    if not candidates:
        raise RuntimeError("No fraud model candidates were trained.")

    # Include the structured-only baseline in selection; multimodal must earn its place.
    best = max(candidates, key=lambda item: item["validation_pr_auc"])

    # Evaluate the selected model on the held-out test period exactly once.
    X_test = best["builder"].transform(te)
    test_probabilities = best["model"].predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_probabilities, best["threshold"])

    fig, ax = plt.subplots(figsize=(7, 5))
    PrecisionRecallDisplay.from_predictions(
        y_test, test_probabilities, ax=ax, name=best["key"]
    )
    ax.set_title("Fraud detection - selected model (held-out test)")
    ax.legend()
    fig.savefig(ARTIFACT_DIR / "fraud_pr_curve.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    joblib.dump(
        {
            "builder": best["builder"],
            "model": best["model"],
            "threshold": best["threshold"],
            "model_name": best["key"],
            "feature_names": best["builder"].feature_names_,
            "fallback_stats": fallback_stats,
        },
        ARTIFACT_DIR / "fraud_model.joblib",
    )

    # Keep the SHAP background drawn from the original, non-resampled training data.
    background = best["builder"].transform(tr.sample(min(500, len(tr)), random_state=0))
    joblib.dump(background, ARTIFACT_DIR / "fraud_background.joblib")

    candidate_validation = {
        item["key"]: {
            "validation_pr_auc": item["validation_pr_auc"],
            "threshold": item["threshold"],
        }
        for item in candidates
    }
    update_metrics(
        "fraud",
        {
            "selected": best["key"],
            "validation_pr_auc": best["validation_pr_auc"],
            "threshold": best["threshold"],
            "test": test_metrics,
            "results": candidate_validation,
        },
    )
    print(
        f"Selected: {best['key']} | "
        f"test PR-AUC={test_metrics['pr_auc']:.4f} | "
        f"test F1={test_metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbert", action="store_true")
    parser.add_argument("--smote", action="store_true")
    run(parser.parse_args())
