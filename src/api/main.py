"""FastAPI service: fraud scoring, credit-risk scoring, complaint classification (+ SHAP explanations)."""
import hmac
import json
import logging
import os
from contextlib import asynccontextmanager

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException, Query

from src.api.schemas import ComplaintResponse, CreditRequest, FraudRequest, RiskResponse, TextRequest
from src.config import ARTIFACT_DIR
from src.db import database as db
from src.explain.shap_utils import RiskExplainer
from src.features.behavioral import add_derived_features
from src.models.train_credit import add_features as add_credit_features
from src.nlp.extraction import analyze

log = logging.getLogger("api")
STATE: dict = {}


def require_api_key(x_api_key: str | None = Header(default=None, alias="X-API-Key")):
    """Require a configured API key for application and data endpoints."""
    expected = os.getenv("API_KEY", "")
    if not expected:
        raise HTTPException(status_code=503, detail="API authentication is not configured")
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key")
    return True


def _load_risk(name):
    path = ARTIFACT_DIR / f"{name}_model.joblib"
    if not path.exists():
        return None
    bundle = joblib.load(path)
    terms = (
        bundle["builder"].tfidf_top_terms()
        if getattr(bundle["builder"], "use_tfidf", False)
        else {}
    )
    bundle["explainer"] = RiskExplainer(
        bundle["model"], bundle["feature_names"], terms
    )
    return bundle


def _load_complaints():
    backend_file = ARTIFACT_DIR / "complaint_backend.txt"
    backend = backend_file.read_text().strip() if backend_file.exists() else "tfidf"
    if backend == "bert" and (ARTIFACT_DIR / "complaint_bert").exists():
        from transformers import pipeline

        return {
            "kind": "bert",
            "pipe": pipeline(
                "text-classification",
                model=str(ARTIFACT_DIR / "complaint_bert"),
                top_k=None,
            ),
        }
    path = ARTIFACT_DIR / "complaint_tfidf.joblib"
    return {
        "kind": "tfidf", "pipe": joblib.load(path)
    } if path.exists() else None


@asynccontextmanager
async def lifespan(app):
    STATE["fraud"] = _load_risk("fraud")
    STATE["credit"] = _load_risk("credit")
    STATE["complaint"] = _load_complaints()
    log.info("loaded models: %s", {key: value is not None for key, value in STATE.items()})
    yield
    STATE.clear()


app = FastAPI(
    title="Multimodal Financial Risk Intelligence API",
    version="1.2.0",
    lifespan=lifespan,
)


def _tier(score, threshold):
    return (
        "high" if score >= threshold
        else "medium" if score >= threshold * 0.5
        else "low"
    )


def _score(task, frame, decisions):
    bundle = STATE.get(task)
    if bundle is None:
        raise HTTPException(
            status_code=503,
            detail=f"{task} model not trained. Run the training pipeline first.",
        )
    features = bundle["builder"].transform(frame)
    score = float(bundle["model"].predict_proba(features)[0, 1])
    explanation = bundle["explainer"].explain(features)
    return RiskResponse(
        score=score,
        threshold=bundle["threshold"],
        decision=decisions[score >= bundle["threshold"]],
        risk_tier=_tier(score, bundle["threshold"]),
        model=bundle["model_name"],
        **explanation,
    )


@app.get("/health")
def health():
    """Unauthenticated liveness probe; returns no application data."""
    return {"status": "ok"}


@app.get("/ready")
def readiness():
    """Unauthenticated readiness probe; returns model names only."""
    missing = [key for key, value in STATE.items() if value is None]
    if missing:
        raise HTTPException(
            status_code=503,
            detail={"status": "not_ready", "models_missing": missing},
        )
    return {"status": "ready", "models_loaded": list(STATE)}


@app.get("/metrics", dependencies=[Depends(require_api_key)])
def metrics():
    path = ARTIFACT_DIR / "metrics.json"
    return json.loads(path.read_text()) if path.exists() else {}


@app.post("/predict/fraud", response_model=RiskResponse, dependencies=[Depends(require_api_key)])
def predict_fraud(req: FraudRequest):
    payload = req.model_dump()
    fraud_bundle = STATE.get("fraud") or {}
    fallback = fraud_bundle.get("fallback_stats", {})
    if "cust_avg_amount" not in req.model_fields_set:
        payload["cust_avg_amount"] = fallback.get("amount_median", payload["cust_avg_amount"])
    if "cust_std_amount" not in req.model_fields_set:
        payload["cust_std_amount"] = fallback.get("amount_std", payload["cust_std_amount"])
    frame = add_derived_features(pd.DataFrame([payload]))
    result = _score(
        "fraud", frame, {True: "REVIEW_OR_BLOCK", False: "APPROVE"}
    )
    db.log_prediction(
        "fraud", result.score, result.decision, req.model_dump(),
        result.model_dump(include={"top_factors"}),
    )
    return result


@app.post("/predict/credit", response_model=RiskResponse, dependencies=[Depends(require_api_key)])
def predict_credit(req: CreditRequest):
    frame = add_credit_features(pd.DataFrame([req.model_dump()]))
    result = _score(
        "credit", frame,
        {True: "HIGH_DEFAULT_RISK", False: "LOW_DEFAULT_RISK"},
    )
    db.log_prediction(
        "credit", result.score, result.decision, req.model_dump(),
        result.model_dump(include={"top_factors"}),
    )
    return result


@app.post("/predict/complaint", response_model=ComplaintResponse, dependencies=[Depends(require_api_key)])
def predict_complaint(req: TextRequest):
    complaint_model = STATE.get("complaint")
    if complaint_model is None:
        raise HTTPException(
            status_code=503,
            detail="Complaint model not trained. Run the training pipeline first.",
        )

    if complaint_model["kind"] == "tfidf":
        pipe = complaint_model["pipe"]
        probabilities = dict(
            zip(pipe.classes_, map(float, pipe.predict_proba([req.text])[0]))
        )
    else:
        outputs = complaint_model["pipe"]([req.text], truncation=True)[0]
        probabilities = {
            item["label"]: float(item["score"]) for item in outputs
        }

    label = max(probabilities, key=probabilities.get)
    result = ComplaintResponse(
        category=label,
        confidence=probabilities[label],
        probabilities=probabilities,
        analysis=analyze(req.text),
    )
    db.log_prediction(
        "complaint", result.confidence, label, req.model_dump(),
        result.analysis,
    )
    return result


@app.post("/extract", dependencies=[Depends(require_api_key)])
def extract(req: TextRequest):
    return analyze(req.text)


@app.get("/predictions/recent", dependencies=[Depends(require_api_key)])
def recent(limit: int = Query(default=50, ge=1, le=500)):
    rows = db.recent_predictions(limit)
    return json.loads(
        rows.to_json(orient="records", date_format="iso")
    )
