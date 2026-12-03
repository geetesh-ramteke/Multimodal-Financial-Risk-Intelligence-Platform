"""FastAPI service: fraud scoring, credit-risk scoring, complaint classification (+ SHAP explanations)."""
import json
import logging
from contextlib import asynccontextmanager
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from src.api.schemas import ComplaintResponse, CreditRequest, FraudRequest, RiskResponse, TextRequest
from src.config import ARTIFACT_DIR
from src.db import database as db
from src.explain.shap_utils import RiskExplainer
from src.features.behavioral import add_derived_features
from src.models.train_credit import add_features as add_credit_features
from src.nlp.extraction import analyze, extract_entities

log = logging.getLogger("api")
STATE: dict = {}


def _load_risk(name):
    path = ARTIFACT_DIR / f"{name}_model.joblib"
    if not path.exists():
        return None
    b = joblib.load(path)
    terms = b["builder"].tfidf_top_terms() if getattr(b["builder"], "use_tfidf", False) else {}
    b["explainer"] = RiskExplainer(b["model"], b["feature_names"], terms)
    return b


def _load_complaints():
    backend_file = ARTIFACT_DIR / "complaint_backend.txt"
    backend = backend_file.read_text().strip() if backend_file.exists() else "tfidf"
    if backend == "bert" and (ARTIFACT_DIR / "complaint_bert").exists():
        from transformers import pipeline
        return {"kind": "bert", "pipe": pipeline("text-classification", model=str(ARTIFACT_DIR / "complaint_bert"), top_k=None)}
    p = ARTIFACT_DIR / "complaint_tfidf.joblib"
    return {"kind": "tfidf", "pipe": joblib.load(p)} if p.exists() else None


@asynccontextmanager
async def lifespan(app):
    STATE["fraud"], STATE["credit"], STATE["complaint"] = _load_risk("fraud"), _load_risk("credit"), _load_complaints()
    log.info("loaded models: %s", {k: v is not None for k, v in STATE.items()})
    yield


app = FastAPI(title="Multimodal Financial Risk Intelligence API", version="1.0.0", lifespan=lifespan)


def _tier(score, thr):
    return "high" if score >= thr else "medium" if score >= thr * 0.5 else "low"


def _score(task, df, decisions):
    b = STATE.get(task)
    if b is None:
        raise HTTPException(503, f"{task} model not trained. Run `make train` first.")
    X = b["builder"].transform(df)
    score = float(b["model"].predict_proba(X)[0, 1])
    ex = b["explainer"].explain(X)
    return RiskResponse(score=score, threshold=b["threshold"], decision=decisions[score >= b["threshold"]],
                        risk_tier=_tier(score, b["threshold"]), model=b["model_name"], **ex)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": {k: v is not None for k, v in STATE.items()}}


@app.get("/metrics")
def metrics():
    p = ARTIFACT_DIR / "metrics.json"
    return json.loads(p.read_text()) if p.exists() else {}


@app.post("/predict/fraud", response_model=RiskResponse)
def predict_fraud(req: FraudRequest):
    df = add_derived_features(pd.DataFrame([req.model_dump()]))
    df["description"] = req.description
    res = _score("fraud", df, {True: "REVIEW_OR_BLOCK", False: "APPROVE"})
    db.log_prediction("fraud", res.score, res.decision, req.model_dump(), res.model_dump(include={"top_factors"}))
    return res


@app.post("/predict/credit", response_model=RiskResponse)
def predict_credit(req: CreditRequest):
    df = add_credit_features(pd.DataFrame([req.model_dump()]))
    res = _score("credit", df, {True: "HIGH_DEFAULT_RISK", False: "LOW_DEFAULT_RISK"})
    db.log_prediction("credit", res.score, res.decision, req.model_dump(), res.model_dump(include={"top_factors"}))
    return res


@app.post("/predict/complaint", response_model=ComplaintResponse)
def predict_complaint(req: TextRequest):
    c = STATE.get("complaint")
    if c is None:
        raise HTTPException(503, "complaint model not trained. Run `make train` first.")
    if c["kind"] == "tfidf":
        pipe = c["pipe"]
        probs = dict(zip(pipe.classes_, map(float, pipe.predict_proba([req.text])[0])))
    else:
        probs = {d["label"]: float(d["score"]) for d in c["pipe"]([req.text], truncation=True)[0]}
    label = max(probs, key=probs.get)
    res = ComplaintResponse(category=label, confidence=probs[label], probabilities=probs, analysis=analyze(req.text))
    db.log_prediction("complaint", res.confidence, label, req.model_dump(), res.analysis)
    return res


@app.post("/extract")
def extract(req: TextRequest):
    return analyze(req.text)


@app.get("/predictions/recent")
def recent(limit: int = 50):
    return json.loads(db.recent_predictions(limit).to_json(orient="records", date_format="iso"))
