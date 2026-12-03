"""Behavioural transaction features.

Batch features (training) are computed leakage-safe: customer statistics use only
PAST transactions (expanding window shifted by one). At inference time the same
four customer-history values are supplied by the caller (or a feature store).
"""
import numpy as np
import pandas as pd

HISTORY_COLS = ["cust_avg_amount", "cust_std_amount", "txn_count_24h", "hours_since_last_txn"]
NUMERIC_COLS = ["amount", "log_amount", "balance_before", "amount_to_balance", "hour", "dayofweek",
                "is_night", "is_weekend", "is_foreign", "amount_zscore"] + HISTORY_COLS
CATEGORICAL_COLS = ["merchant_category", "channel", "device_type"]
TEXT_COL = "description"


def add_customer_history(df: pd.DataFrame) -> pd.DataFrame:
    """Adds HISTORY_COLS using only information available before each transaction."""
    df = df.sort_values(["customer_id", "timestamp"]).copy()
    g = df.groupby("customer_id")["amount"]
    df["cust_avg_amount"] = g.transform(lambda s: s.expanding().mean().shift(1))
    df["cust_std_amount"] = g.transform(lambda s: s.expanding().std().shift(1))
    prev_ts = df.groupby("customer_id")["timestamp"].shift(1)
    df["hours_since_last_txn"] = (df["timestamp"] - prev_ts).dt.total_seconds() / 3600

    counts = np.zeros(len(df), dtype=int)
    secs = (df["timestamp"] - pd.Timestamp("1970-01-01")).dt.total_seconds().to_numpy()
    for _, idx in df.groupby("customer_id", sort=False).indices.items():
        t = secs[idx]  # df is sorted by (customer, timestamp) so t is ascending
        counts[idx] = np.arange(len(t)) - np.searchsorted(t, t - 86400, side="left")
    df["txn_count_24h"] = counts
    # cold-start fills
    df["cust_avg_amount"] = df["cust_avg_amount"].fillna(df["amount"].median())
    df["cust_std_amount"] = df["cust_std_amount"].fillna(df["amount"].std()).replace(0, df["amount"].std())
    df["hours_since_last_txn"] = df["hours_since_last_txn"].fillna(24 * 30)
    return df.sort_values("timestamp").reset_index(drop=True)


def add_derived_features(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features; works for a single-row frame at inference time."""
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"])
    df["hour"] = ts.dt.hour
    df["dayofweek"] = ts.dt.dayofweek
    df["is_night"] = ((df["hour"] <= 5) | (df["hour"] >= 22)).astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["log_amount"] = np.log1p(df["amount"])
    df["amount_to_balance"] = df["amount"] / (df["balance_before"] + 1.0)
    std = df["cust_std_amount"].replace(0, np.nan).fillna(1.0)
    df["amount_zscore"] = (df["amount"] - df["cust_avg_amount"]) / std
    return df


def build_transaction_frame(raw: pd.DataFrame) -> pd.DataFrame:
    raw = raw.copy()
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    return add_derived_features(add_customer_history(raw))
