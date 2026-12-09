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
    """Fit/transform into a dense float32 feature matrix.

    Numeric imputation statistics, categorical encoders, TF-IDF, SVD and PCA
    are all fitted on the training data and reused unchanged at inference.
    """

    def __init__(self, numeric_cols, categorical_cols, text_col, use_tfidf=True, use_sbert=False,
                 tfidf_dim=32, sbert_dim=32, sbert_model=SBERT_MODEL):
        self.numeric_cols = list(numeric_cols)
        self.categorical_cols = list(categorical_cols)
        self.text_col = text_col
        self.use_tfidf, self.use_sbert = use_tfidf, use_sbert
        self.tfidf_dim, self.sbert_dim, self.sbert_model_name = tfidf_dim, sbert_dim, sbert_model
        self._sbert = None

    def _embed(self, texts):
        if self._sbert is None:
            from sentence_transformers import SentenceTransformer
            self._sbert = SentenceTransformer(self.sbert_model_name)
        return self._sbert.encode(
            list(texts), batch_size=128, show_progress_bar=False, normalize_embeddings=True
        )

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_sbert"] = None
        return state

    def fit(self, df: pd.DataFrame):
        numeric = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        self.numeric_medians_ = numeric.median().fillna(0.0)
        self.cat_enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)

        if self.categorical_cols:
            categories = df[self.categorical_cols].fillna("__MISSING__").astype(str)
            self.cat_enc.fit(categories)

        names = list(self.numeric_cols) + list(self.categorical_cols)
        texts = df[self.text_col].fillna("").astype(str)

        if self.use_tfidf:
            self.tfidf = TfidfVectorizer(
                ngram_range=(1, 2), min_df=3, max_features=5000, sublinear_tf=True
            )
            matrix = self.tfidf.fit_transform(texts)
            if matrix.shape[1] == 0:
                raise ValueError(
                    "TF-IDF vocabulary is empty. Provide more training text or lower min_df."
                )
            n_components = min(self.tfidf_dim, matrix.shape[0], matrix.shape[1])
            self.svd = TruncatedSVD(n_components=n_components, random_state=SEED).fit(matrix)
            names += [f"tfidf_svd_{i}" for i in range(n_components)]

        if self.use_sbert:
            embeddings = self._embed(texts)
            n_components = min(self.sbert_dim, embeddings.shape[0], embeddings.shape[1])
            self.pca = PCA(n_components=n_components, random_state=SEED).fit(embeddings)
            names += [f"sbert_pca_{i}" for i in range(n_components)]

        self.feature_names_ = names
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        numeric = df[self.numeric_cols].apply(pd.to_numeric, errors="coerce")
        numeric = numeric.fillna(self.numeric_medians_).fillna(0.0)
        parts = [numeric.to_numpy(dtype=np.float32)]

        if self.categorical_cols:
            categories = df[self.categorical_cols].fillna("__MISSING__").astype(str)
            parts.append(self.cat_enc.transform(categories).astype(np.float32))

        texts = df[self.text_col].fillna("").astype(str)
        if self.use_tfidf:
            parts.append(self.svd.transform(self.tfidf.transform(texts)).astype(np.float32))
        if self.use_sbert:
            parts.append(self.pca.transform(self._embed(texts)).astype(np.float32))

        return np.hstack(parts).astype(np.float32)

    def fit_transform(self, df):
        return self.fit(df).transform(df)

    def tfidf_top_terms(self, k=8):
        """Return representative terms for each SVD component."""
        if not self.use_tfidf:
            return {}
        terms = np.array(self.tfidf.get_feature_names_out())
        return {
            f"tfidf_svd_{i}": terms[np.argsort(-np.abs(component))[:k]].tolist()
            for i, component in enumerate(self.svd.components_)
        }
