"""Multimodal feature builder: structured + TF-IDF(SVD) + Sentence-Transformer embeddings."""
from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OrdinalEncoder
from src.config import SBERT_MODEL, SEED

log = logging.getLogger(__name__)


class MultimodalFeatureBuilder:
    """fit/transform -> dense float32 matrix + feature names.

    use_tfidf : TF-IDF (1-2 grams) compressed by TruncatedSVD
    use_sbert : Sentence-Transformer embeddings compressed by PCA (needs requirements-nlp.txt)
    """

    def __init__(self, numeric_cols, categorical_cols, text_col, use_tfidf=True, use_sbert=False,
                 tfidf_dim=32, sbert_dim=32, sbert_model=SBERT_MODEL):
        self.numeric_cols, self.categorical_cols, self.text_col = list(numeric_cols), list(categorical_cols), text_col
        self.use_tfidf, self.use_sbert = use_tfidf, use_sbert
        self.tfidf_dim, self.sbert_dim, self.sbert_model_name = tfidf_dim, sbert_dim, sbert_model
        self._sbert = None

    # -- helpers
    def _embed(self, texts):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer
            self._sbert = SentenceTransformer(self.sbert_model_name)
        return self._sbert.encode(list(texts), batch_size=128, show_progress_bar=False, normalize_embeddings=True)

    def __getstate__(self):  # don't pickle the big transformer; it is lazily reloaded
        s = self.__dict__.copy()
        s["_sbert"] = None
        return s

    # -- API
    def fit(self, df: pd.DataFrame):
        self.cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if self.categorical_cols:
            self.cat_enc.fit(df[self.categorical_cols])
        names = list(self.numeric_cols) + list(self.categorical_cols)
        texts = df[self.text_col].fillna("").astype(str)
        if self.use_tfidf:
            self.tfidf = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=5000, sublinear_tf=True)
            X = self.tfidf.fit_transform(texts)
            self.svd = TruncatedSVD(self.tfidf_dim, random_state=SEED).fit(X)
            names += [f"tfidf_svd_{i}" for i in range(self.tfidf_dim)]
        if self.use_sbert:
            self.pca = PCA(self.sbert_dim, random_state=SEED).fit(self._embed(texts))
            names += [f"sbert_pca_{i}" for i in range(self.sbert_dim)]
        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        parts = [df[self.numeric_cols].to_numpy(dtype=np.float32)]
        if self.categorical_cols:
            parts.append(self.cat_enc.transform(df[self.categorical_cols]).astype(np.float32))
        texts = df[self.text_col].fillna("").astype(str)
        if self.use_tfidf:
            parts.append(self.svd.transform(self.tfidf.transform(texts)).astype(np.float32))
        if self.use_sbert:
            parts.append(self.pca.transform(self._embed(texts)).astype(np.float32))
        return np.hstack(parts)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def tfidf_top_terms(self, k=8):
        """Human-readable top terms per SVD component (used for explanations)."""
        terms = np.array(self.tfidf.get_feature_names_out())
        return {f"tfidf_svd_{i}": terms[np.argsort(-np.abs(c))[:k]].tolist() for i, c in enumerate(self.svd.components_)}
