"""PostgreSQL access layer (SQLAlchemy). Every function degrades gracefully if the DB is unavailable."""
import json
import logging
import pandas as pd
from sqlalchemy import create_engine, text
from src.config import DATA_DIR, DATABASE_URL, ROOT

log = logging.getLogger(__name__)
_engine = None


def get_engine():
    global _engine
    if _engine is None and DATABASE_URL:
        _engine = create_engine(DATABASE_URL, pool_pre_ping=True)
    return _engine


def init_schema():
    eng = get_engine()
    with eng.begin() as c:
        c.exec_driver_sql((ROOT / "sql" / "init.sql").read_text())


def load_csvs():
    eng = get_engine()
    init_schema()
    for table in ["transactions", "loans", "complaints"]:
        df = pd.read_csv(DATA_DIR / f"{table}.csv")
        with eng.begin() as c:
            c.execute(text(f"TRUNCATE {table}"))
        df.to_sql(table, eng, if_exists="append", index=False, chunksize=5000, method="multi")
        print(f"loaded {len(df)} rows into {table}")


def _audit_summary(request, explanation):
    """Return metadata only; never persist caller text, PII, or feature values."""
    return (
        {"provided_fields": sorted(request.keys())},
        {"explanation_available": bool(explanation)},
    )


def log_prediction(task, score, label, request, explanation):
    eng = get_engine()
    if eng is None:
        return False
    # Minimize stored data: raw financial inputs, free text, account references,
    # extracted entities, and explanation values are deliberately not retained.
    request_summary, explanation_summary = _audit_summary(request, explanation)
    try:
        with eng.begin() as c:
            c.execute(text("INSERT INTO predictions(task,score,label,request,explanation) "
                           "VALUES (:t,:s,:l,CAST(:r AS JSONB),CAST(:e AS JSONB))"),
                      dict(t=task, s=score, l=label,
                           r=json.dumps(request_summary),
                           e=json.dumps(explanation_summary)))
        return True
    except Exception as exc:  # never let logging break scoring
        log.warning("prediction logging failed: %s", exc)
        return False


def recent_predictions(limit=50) -> pd.DataFrame:
    eng = get_engine()
    if eng is None:
        return pd.DataFrame()
    try:
        return pd.read_sql(text("SELECT id,created_at,task,score,label FROM predictions ORDER BY id DESC LIMIT :n"),
                           eng, params={"n": limit})
    except Exception:
        return pd.DataFrame()


if __name__ == "__main__":
    load_csvs()
