"""SHAP explanations for tree models -> human-readable risk factors."""
from __future__ import annotations
import numpy as np


def _positive_class_values(sv):
    if isinstance(sv, list):  # older shap / lightgbm: [neg, pos]
        sv = sv[1]
    sv = np.asarray(sv)
    return sv[..., 1] if sv.ndim == 3 else sv


class RiskExplainer:
    def __init__(self, model, feature_names, tfidf_terms=None):
        import shap
        self.explainer = shap.TreeExplainer(model)
        self.names = list(feature_names)
        self.tfidf_terms = tfidf_terms or {}

    def explain(self, X: np.ndarray, top_k: int = 6):
        sv = _positive_class_values(self.explainer.shap_values(X))[0]
        base = self.explainer.expected_value
        base = float(np.ravel(base)[-1])
        order = np.argsort(-np.abs(sv))[:top_k]
        factors = []
        for i in order:
            name = self.names[i]
            f = {"feature": name, "value": float(X[0, i]), "shap": float(sv[i]),
                 "direction": "increases_risk" if sv[i] > 0 else "decreases_risk"}
            if name in self.tfidf_terms:
                f["text_terms"] = self.tfidf_terms[name]
            factors.append(f)
        return {"base_value": base, "top_factors": factors}

    def global_importance(self, X: np.ndarray):
        sv = _positive_class_values(self.explainer.shap_values(X))
        imp = np.abs(sv).mean(0)
        return sorted(zip(self.names, imp.tolist()), key=lambda t: -t[1])
