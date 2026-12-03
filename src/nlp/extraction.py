"""Information extraction + lightweight semantic analysis for complaints / banking messages."""
import re
from typing import Dict, List

AMOUNT_RE = re.compile(r"(?:\$|USD\s?|INR\s?|Rs\.?\s?|₹)\s?(\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)", re.I)
DATE_RE = re.compile(r"\b(\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2})\b")
ACCT_RE = re.compile(r"(?:account|acct|card|loan|reference|ref|number)\s*(?:number|no\.?|#)?\s*(?:ending\s*)?(\d{4,})", re.I)
ENDING_RE = re.compile(r"ending\s*(\d{4})", re.I)
PHONE_RE = re.compile(r"\b(?:\+?\d{1,3}[\s-]?)?\d{10}\b")

URGENCY = ["urgent", "immediately", "escalate", "regulator", "unacceptable", "legal", "ombudsman", "lawsuit"]
NEGATIVE = ["unauthorized", "stole", "fraud", "late", "overdue", "frozen", "incorrect", "refused", "never", "without notice"]
TOPIC_HINTS = {
    "fraud_unauthorized": ["unauthorized", "stole", "did not make", "fraud"],
    "mortgage": ["mortgage", "escrow"],
    "credit_card": ["credit card", "annual fee", "credit limit"],
    "loan_servicing": ["emi", "loan", "lender"],
    "account_management": ["savings account", "frozen", "address", "branch"],
}


def extract_entities(text: str) -> Dict[str, List[str]]:
    accts = set(ACCT_RE.findall(text)) | set(ENDING_RE.findall(text))
    return {
        "amounts": [a for a in AMOUNT_RE.findall(text)],
        "dates": DATE_RE.findall(text),
        "account_refs": [("*" * (len(a) - 4)) + a[-4:] for a in sorted(accts)],  # masked for PII safety
        "phones": ["[REDACTED]" for _ in PHONE_RE.findall(text)],
    }


def analyze(text: str) -> Dict:
    low = text.lower()
    urg = [w for w in URGENCY if w in low]
    neg = [w for w in NEGATIVE if w in low]
    hints = {k: sum(h in low for h in v) for k, v in TOPIC_HINTS.items()}
    return {"entities": extract_entities(text), "urgency_terms": urg, "negative_terms": neg,
            "priority": "high" if (len(urg) >= 1 and len(neg) >= 1) or len(urg) >= 2 else "normal",
            "keyword_topic_hint": max(hints, key=hints.get) if any(hints.values()) else None}


class SemanticIndex:
    """Nearest-neighbour search over complaints (Sentence-Transformers if installed, else TF-IDF)."""

    def __init__(self, texts: List[str], use_sbert: bool = False):
        import numpy as np
        self.texts, self.np, self.use_sbert = list(texts), np, use_sbert
        if use_sbert:
            from sentence_transformers import SentenceTransformer
            from src.config import SBERT_MODEL
            self.enc = SentenceTransformer(SBERT_MODEL)
            self.M = self.enc.encode(self.texts, normalize_embeddings=True, show_progress_bar=False)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(sublinear_tf=True, ngram_range=(1, 2))
            self.M = self.vec.fit_transform(self.texts)

    def search(self, query: str, k: int = 5):
        if self.use_sbert:
            sims = self.M @ self.enc.encode([query], normalize_embeddings=True)[0]
        else:
            sims = (self.M @ self.vec.transform([query]).T).toarray().ravel()
        top = self.np.argsort(-sims)[:k]
        return [{"text": self.texts[i], "similarity": float(sims[i])} for i in top]
