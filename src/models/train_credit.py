"""Train loan-default (credit risk) models on structured data + loan-officer notes."""
import argparse
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from src.config import ARTIFACT_DIR, DATA_DIR, SEED
from src.features.multimodal import MultimodalFeatureBuilder
from src.models.common import best_f1_threshold, evaluate, make_models, update_metrics

NUMERIC = ["age", "annual_income", "loan_amount", "term_months", "credit_score", "dti", "employment_years",
           "num_delinquencies", "loan_to_income", "monthly_payment_ratio"]
CATEGORICAL = ["purpose"]
TEXT = "loan_notes"


def add_features(df):
    df = df.copy()
    df["loan_to_income"] = df["loan_amount"] / (df["annual_income"] + 1)
    df["monthly_payment_ratio"] = (df["loan_amount"] / df["term_months"]) / (df["annual_income"] / 12 + 1)
    return df


def run(args):
    df = add_features(pd.read_csv(DATA_DIR / "loans.csv"))
    tr, tmp = train_test_split(df, test_size=0.3, stratify=df["default"], random_state=SEED)
    va, te = train_test_split(tmp, test_size=0.5, stratify=tmp["default"], random_state=SEED)
    pos_weight = (tr["default"] == 0).sum() / (tr["default"] == 1).sum()
    configs = {"structured_only": dict(use_tfidf=False), "multimodal_tfidf": dict(use_tfidf=True, tfidf_dim=16)}
    if args.sbert:
        configs["multimodal_tfidf_sbert"] = dict(use_tfidf=True, use_sbert=True, tfidf_dim=16, sbert_dim=16)
    results, best = {}, None
    for cname, cfg in configs.items():
        fb = MultimodalFeatureBuilder(NUMERIC, CATEGORICAL, TEXT, **cfg)
        Xtr, Xva, Xte = fb.fit_transform(tr), fb.transform(va), fb.transform(te)
        for mname, model in make_models(pos_weight).items():
            model.fit(Xtr, tr["default"])
            pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
            thr = best_f1_threshold(va["default"].to_numpy(), pva)
            m = evaluate(te["default"].to_numpy(), pte, thr)
            key = f"{cname}/{mname}"
            results[key] = m
            print(f"{key:40s} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} F1={m['f1']:.3f}")
            vpr = evaluate(va["default"].to_numpy(), pva, thr)["pr_auc"]
            if cname != "structured_only" and (best is None or vpr > best["vpr"]):
                best = dict(vpr=vpr, key=key, fb=fb, model=model, thr=thr)
    joblib.dump({"builder": best["fb"], "model": best["model"], "threshold": best["thr"],
                 "model_name": best["key"], "feature_names": best["fb"].feature_names_},
                ARTIFACT_DIR / "credit_model.joblib")
    joblib.dump(best["fb"].transform(tr.sample(500, random_state=0)), ARTIFACT_DIR / "credit_background.joblib")
    update_metrics("credit", {"selected": best["key"], "results": results})
    print("Selected:", best["key"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sbert", action="store_true")
    run(ap.parse_args())
