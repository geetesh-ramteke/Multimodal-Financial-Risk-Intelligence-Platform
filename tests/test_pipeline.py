import numpy as np
import pandas as pd
import pytest
from src.data.generate_synthetic import make_complaints, make_loans, make_transactions
from src.features.behavioral import CATEGORICAL_COLS, NUMERIC_COLS, TEXT_COL, build_transaction_frame
from src.features.multimodal import MultimodalFeatureBuilder
from src.nlp.extraction import analyze, extract_entities


@pytest.fixture(scope="module")
def txn():
    return make_transactions(4000, n_customers=150)


def test_generators_shapes_and_rates(txn):
    assert 0.005 < txn.is_fraud.mean() < 0.04
    assert 0.05 < make_loans(2000).default.mean() < 0.4
    assert make_complaints(300).category.nunique() == 5


def test_behavioral_features_are_leakage_safe(txn):
    df = build_transaction_frame(txn)
    first = df.sort_values("timestamp").groupby("customer_id").head(1)
    # first txn per customer has no history -> hours_since_last_txn falls back to the cold-start value
    assert (first["hours_since_last_txn"] == 24 * 30).all()
    assert (df["txn_count_24h"] >= 0).all()
    # expanding mean of row i must not include row i itself
    c = df[df.customer_id == df.customer_id.iloc[0]].sort_values("timestamp")
    if len(c) > 2:
        assert np.isclose(c["cust_avg_amount"].iloc[2], c["amount"].iloc[:2].mean())


def test_multimodal_builder_shapes(txn):
    df = build_transaction_frame(txn)
    fb = MultimodalFeatureBuilder(NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL, use_tfidf=True, tfidf_dim=8)
    X = fb.fit_transform(df)
    assert X.shape == (len(df), len(NUMERIC_COLS) + len(CATEGORICAL_COLS) + 8)
    assert len(fb.feature_names_) == X.shape[1]
    assert np.isfinite(X).all()


def test_extraction():
    t = "Unauthorized transactions of $1,250.00 on my account ending 4821 dated 12/03/2024. I will escalate."
    e = extract_entities(t)
    assert "1,250.00" in e["amounts"]
    assert "12/03/2024" in e["dates"]
    assert e["account_refs"] == ["4821"]
    assert analyze(t)["priority"] == "high"


def test_models_train_and_beat_baseline(txn):
    pytest.importorskip("xgboost")
    from src.models.common import evaluate, make_models
    df = build_transaction_frame(txn).sort_values("timestamp")
    cut = int(len(df) * 0.8)
    tr, te = df.iloc[:cut], df.iloc[cut:]
    fb = MultimodalFeatureBuilder(NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL, tfidf_dim=8)
    Xtr, Xte = fb.fit_transform(tr), fb.transform(te)
    w = (tr.is_fraud == 0).sum() / tr.is_fraud.sum()
    for m in make_models(w).values():
        m.fit(Xtr, tr.is_fraud)
        res = evaluate(te.is_fraud.to_numpy(), m.predict_proba(Xte)[:, 1], 0.5)
        assert res["pr_auc"] > te.is_fraud.mean() * 3
