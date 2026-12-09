"""Train loan-default (credit risk) models on structured data + loan-officer notes."""
import argparse
import joblib
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split

from src.config import ARTIFACT_DIR, DATA_DIR, SEED
from src.features.multimodal import MultimodalFeatureBuilder
from src.models.common import best_f1_threshold, evaluate, make_models, update_metrics

NUMERIC = [
    "age", "annual_income", "loan_amount", "term_months", "credit_score", "dti",
    "employment_years", "num_delinquencies", "loan_to_income", "monthly_payment_ratio",
]
CATEGORICAL = ["purpose"]
TEXT = "loan_notes"


def add_features(df):
    df = df.copy()
    df["loan_to_income"] = df["loan_amount"] / (df["annual_income"] + 1)
    safe_term = df["term_months"].clip(lower=1)
    df["monthly_payment_ratio"] = (
        (df["loan_amount"] / safe_term) / (df["annual_income"] / 12 + 1)
    )
    return df


def _check_classes(name, labels):
    classes = set(pd.Series(labels).dropna().unique().tolist())
    if classes != {0, 1}:
        raise ValueError(
            f"{name} must contain both default classes (0 and 1); found {sorted(classes)}."
        )


def run(args):
    df = add_features(pd.read_csv(DATA_DIR / "loans.csv"))
    tr, tmp = train_test_split(
        df, test_size=0.3, stratify=df["default"], random_state=SEED
    )
    va, te = train_test_split(
        tmp, test_size=0.5, stratify=tmp["default"], random_state=SEED
    )

    y_train = tr["default"].astype(int).to_numpy()
    y_val = va["default"].astype(int).to_numpy()
    y_test = te["default"].astype(int).to_numpy()
    _check_classes("Training split", y_train)
    _check_classes("Validation split", y_val)
    _check_classes("Test split", y_test)

    pos_weight = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    configs = {
        "structured_only": dict(use_tfidf=False),
        "multimodal_tfidf": dict(use_tfidf=True, tfidf_dim=16),
    }
    if args.sbert:
        configs["multimodal_tfidf_sbert"] = dict(
            use_tfidf=True, use_sbert=True, tfidf_dim=16, sbert_dim=16
        )

    candidates = []
    for config_name, config in configs.items():
        builder = MultimodalFeatureBuilder(NUMERIC, CATEGORICAL, TEXT, **config)
        X_train = builder.fit_transform(tr)
        X_val = builder.transform(va)

        for model_name, model in make_models(pos_weight).items():
            model.fit(X_train, y_train)
            val_probabilities = model.predict_proba(X_val)[:, 1]
            val_pr_auc = float(average_precision_score(y_val, val_probabilities))
            threshold = best_f1_threshold(y_val, val_probabilities)
            key = f"{config_name}/{model_name}"
            candidates.append({
                "key": key,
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
        raise RuntimeError("No credit-risk model candidates were trained.")

    # Keep the structured baseline eligible: text features should demonstrate value.
    best = max(candidates, key=lambda item: item["validation_pr_auc"])

    # Test data is transformed and scored only after model selection is complete.
    X_test = best["builder"].transform(te)
    test_probabilities = best["model"].predict_proba(X_test)[:, 1]
    test_metrics = evaluate(y_test, test_probabilities, best["threshold"])

    joblib.dump(
        {
            "builder": best["builder"],
            "model": best["model"],
            "threshold": best["threshold"],
            "model_name": best["key"],
            "feature_names": best["builder"].feature_names_,
        },
        ARTIFACT_DIR / "credit_model.joblib",
    )
    background = best["builder"].transform(tr.sample(min(500, len(tr)), random_state=0))
    joblib.dump(background, ARTIFACT_DIR / "credit_background.joblib")

    candidate_validation = {
        item["key"]: {
            "validation_pr_auc": item["validation_pr_auc"],
            "threshold": item["threshold"],
        }
        for item in candidates
    }
    update_metrics(
        "credit",
        {
            "selected": best["key"],
            "validation_pr_auc": best["validation_pr_auc"],
            "threshold": best["threshold"],
            "test": test_metrics,
            "results": candidate_validation,
        },
    )
    print(
        f"Selected: {best['key']} | test PR-AUC={test_metrics['pr_auc']:.4f} "
        f"| test F1={test_metrics['f1']:.4f}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sbert", action="store_true")
    run(parser.parse_args())
