"""Central configuration."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
ARTIFACT_DIR = ROOT / "artifacts"
SEED = 42

DATABASE_URL = os.getenv("DATABASE_URL", "")  # empty => DB logging disabled
SBERT_MODEL = os.getenv("SBERT_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
BERT_MODEL = os.getenv("BERT_MODEL", "distilbert-base-uncased")

DATA_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
