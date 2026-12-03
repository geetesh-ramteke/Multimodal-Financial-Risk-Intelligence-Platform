"""Train fraud detection models (XGBoost / LightGBM) on multimodal features.

Usage:
  python -m src.models.train_fraud                 # TF-IDF multimodal
  python -m src.models.train_fraud --sbert         # + Sentence-Transformer embeddings
  python -m src.models.train_fraud --smote         # SMOTE on top of class weights
"""
import argparse
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import PrecisionRecallDisplay
from src.config import ARTIFACT_DIR, DATA_DIR
from src.features.behavioral import CATEGORICAL_COLS, NUMERIC_COLS, TEXT_COL, build_transaction_frame
from src.features.multimodal import MultimodalFeatureBuilder
from src.models.common import best_f1_threshold, evaluate, make_models, update_metrics


def time_split(df, val=0.15, test=0.15):
    df = df.sort_values("timestamp").reset_index(drop=True)
    n = len(df)
    a, b = int(n * (1 - val - test)), int(n * (1 - test))
    return df.iloc[:a], df.iloc[a:b], df.iloc[b:]


def run(args):
    raw = pd.read_csv(DATA_DIR / "transactions.csv")
    df = build_transaction_frame(raw)
    tr, va, te = time_split(df)
    print(f"train={len(tr)} val={len(va)} test={len(te)} fraud_rate={df.is_fraud.mean():.3%}")
    pos_weight = (tr.is_fraud == 0).sum() / max(tr.is_fraud.sum(), 1)

    configs = {"structured_only": dict(use_tfidf=False, use_sbert=False),
               "multimodal_tfidf": dict(use_tfidf=True, use_sbert=False)}
    if args.sbert:
        configs["multimodal_tfidf_sbert"] = dict(use_tfidf=True, use_sbert=True)

    results, best = {}, None
    fig, ax = plt.subplots(figsize=(7, 5))
    for cname, cfg in configs.items():
        fb = MultimodalFeatureBuilder(NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL, **cfg)
        Xtr, Xva, Xte = fb.fit_transform(tr), fb.transform(va), fb.transform(te)
        ytr = tr.is_fraud.to_numpy()
        if args.smote:
            from imblearn.over_sampling import SMOTE
            Xtr, ytr = SMOTE(sampling_strategy=0.2, random_state=42).fit_resample(Xtr, ytr)
            w = (ytr == 0).sum() / (ytr == 1).sum()
        else:
            w = pos_weight
        for mname, model in make_models(w).items():
            model.fit(Xtr, ytr)
            pva, pte = model.predict_proba(Xva)[:, 1], model.predict_proba(Xte)[:, 1]
            thr = best_f1_threshold(va.is_fraud.to_numpy(), pva)  # threshold tuned on validation only
            m = evaluate(te.is_fraud.to_numpy(), pte, thr)
            key = f"{cname}/{mname}"
            results[key] = m
            print(f"{key:40s} PR-AUC={m['pr_auc']:.4f} ROC-AUC={m['roc_auc']:.4f} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
            PrecisionRecallDisplay.from_predictions(te.is_fraud, pte, ax=ax, name=key)
            val_pr = evaluate(va.is_fraud.to_numpy(), pva, thr)["pr_auc"]
            if cname != "structured_only" and (best is None or val_pr > best["val_pr"]):
                best = dict(val_pr=val_pr, key=key, builder=fb, model=model, thr=thr, mname=mname)
    ax.set_title("Fraud detection - precision/recall (test)")
    ax.legend(fontsize=7)
    fig.savefig(ARTIFACT_DIR / "fraud_pr_curve.png", dpi=130, bbox_inches="tight")

    joblib.dump({"builder": best["builder"], "model": best["model"], "threshold": best["thr"],
                 "model_name": best["key"], "feature_names": best["builder"].feature_names_},
                ARTIFACT_DIR / "fraud_model.joblib")
    # small background sample for SHAP / dashboard
    bg = tr.sample(min(500, len(tr)), random_state=0)
    joblib.dump(best["builder"].transform(bg), ARTIFACT_DIR / "fraud_background.joblib")
    update_metrics("fraud", {"selected": best["key"], "results": results})
    print("Selected:", best["key"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sbert", action="store_true")
    ap.add_argument("--smote", action="store_true")
    run(ap.parse_args())
