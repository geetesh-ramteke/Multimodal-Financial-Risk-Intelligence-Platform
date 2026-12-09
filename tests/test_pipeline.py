import numpy as np
import pandas as pd
import pytest

from src.data.generate_synthetic import make_complaints, make_loans, make_transactions
from src.features.behavioral import (
    CATEGORICAL_COLS,
    NUMERIC_COLS,
    TEXT_COL,
    add_customer_history,
    build_transaction_frame,
)
from src.features.multimodal import MultimodalFeatureBuilder
from src.nlp.extraction import analyze, extract_entities


@pytest.fixture(scope="module")
def txn():
    return make_transactions(4000, n_customers=150)


def test_generators_shapes_and_rates(txn):
    assert 0.005 < txn.is_fraud.mean() < 0.04
    assert 0.05 < make_loans(2000).default.mean() < 0.4
    assert make_complaints(300).category.nunique() == 5


def test_behavioral_features_are_past_only(txn):
    df = build_transaction_frame(
        txn,
        fallback_stats={"amount_median": 123.0, "amount_std": 45.0},
    )
    first = df.sort_values("timestamp").groupby("customer_id").head(1)
    assert (first["hours_since_last_txn"] == 24 * 30).all()
    assert (df["txn_count_24h"] >= 0).all()

    customer_id = df["customer_id"].iloc[0]
    customer = df[df.customer_id == customer_id].sort_values("timestamp")
    if len(customer) > 2:
        expected = customer["amount"].iloc[:2].mean()
        assert np.isclose(customer["cust_avg_amount"].iloc[2], expected)


def test_behavioral_cold_start_uses_training_fallback_not_future_rows():
    base = pd.DataFrame({
        "customer_id": [1, 2],
        "timestamp": pd.to_datetime(["2024-01-01", "2024-01-02"]),
        "amount": [100.0, 200.0],
    })
    fallback = {"amount_median": 75.0, "amount_std": 25.0}
    original = add_customer_history(base, fallback_stats=fallback)

    extended = pd.concat([
        base,
        pd.DataFrame({
            "customer_id": [3],
            "timestamp": pd.to_datetime(["2030-01-01"]),
            "amount": [1_000_000.0],
        }),
    ], ignore_index=True)
    changed = add_customer_history(extended, fallback_stats=fallback)

    assert original.loc[0, "cust_avg_amount"] == 75.0
    assert changed.loc[0, "cust_avg_amount"] == 75.0
    assert original.loc[0, "cust_std_amount"] == 25.0
    assert changed.loc[0, "cust_std_amount"] == 25.0


def test_multimodal_builder_shapes_and_imputes_missing_values(txn):
    df = build_transaction_frame(
        txn,
        fallback_stats={"amount_median": 100.0, "amount_std": 20.0},
    )
    builder = MultimodalFeatureBuilder(
        NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL,
        use_tfidf=True, tfidf_dim=8,
    )
    train = df.iloc[:3000].copy()
    test = df.iloc[3000:].copy()
    builder.fit(train)
    test.loc[test.index[0], "amount"] = np.nan
    features = builder.transform(test)

    expected_columns = len(NUMERIC_COLS) + len(CATEGORICAL_COLS) + len(builder.svd.components_)
    assert features.shape == (len(test), expected_columns)
    assert len(builder.feature_names_) == features.shape[1]
    assert np.isfinite(features).all()


def test_extraction():
    text = (
        "Unauthorized transactions of $1,250.00 on my account ending 4821 "
        "dated 12/03/2024. I will escalate."
    )
    entities = extract_entities(text)
    assert "1,250.00" in entities["amounts"]
    assert "12/03/2024" in entities["dates"]
    assert entities["account_refs"] == ["4821"]
    assert analyze(text)["priority"] == "high"


def test_threshold_selection_uses_binary_labels():
    from src.models.common import best_f1_threshold

    threshold = best_f1_threshold(
        np.array([0, 0, 1, 1]), np.array([0.1, 0.2, 0.8, 0.9])
    )
    assert 0.2 < threshold <= 0.9

    with pytest.raises(ValueError, match="both target classes"):
        best_f1_threshold(np.array([0, 0, 0]), np.array([0.1, 0.2, 0.3]))


def test_models_train_and_beat_baseline(txn):
    pytest.importorskip("xgboost")
    pytest.importorskip("lightgbm")
    from src.models.common import evaluate, make_models

    df = build_transaction_frame(
        txn,
        fallback_stats={"amount_median": float(txn.amount.median()),
                        "amount_std": float(txn.amount.std())},
    ).sort_values("timestamp")
    cut = int(len(df) * 0.8)
    train, test = df.iloc[:cut], df.iloc[cut:]
    builder = MultimodalFeatureBuilder(
        NUMERIC_COLS, CATEGORICAL_COLS, TEXT_COL, tfidf_dim=8
    )
    X_train, X_test = builder.fit_transform(train), builder.transform(test)
    weights = (train.is_fraud == 0).sum() / train.is_fraud.sum()

    for model in make_models(weights).values():
        model.fit(X_train, train.is_fraud)
        result = evaluate(
            test.is_fraud.to_numpy(),
            model.predict_proba(X_test)[:, 1],
            0.5,
        )
        assert result["pr_auc"] > test.is_fraud.mean() * 3
