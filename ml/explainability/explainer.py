"""SHAP-based global and local explainability for trained sklearn pipelines."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def _clean_feature_name(raw_name: str) -> str:
    """Make ColumnTransformer feature names readable."""
    return (
        raw_name.replace("num__", "")
        .replace("cat__", "")
        .replace("code_module_", "module_")
    )


def get_transformed_feature_names(pipeline: Any) -> List[str]:
    """Extract output feature names from the pipeline's preprocessor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    if hasattr(preprocessor, "get_feature_names_out"):
        return [_clean_feature_name(n) for n in preprocessor.get_feature_names_out()]
    return []


def compute_model_feature_importance(pipeline: Any) -> List[Dict[str, Any]]:
    """Extract native feature importances or mean |coef| from the fitted estimator."""
    estimator = pipeline.named_steps["classifier"]
    names = get_transformed_feature_names(pipeline)

    if hasattr(estimator, "feature_importances_"):
        raw_vals = np.asarray(estimator.feature_importances_, dtype=float)
    elif hasattr(estimator, "coef_"):
        coef = np.asarray(estimator.coef_, dtype=float)
        raw_vals = np.mean(np.abs(coef), axis=0) if coef.ndim == 2 else np.abs(coef)
    else:
        return []

    if len(names) != len(raw_vals):
        names = [f"feature_{i}" for i in range(len(raw_vals))]

    total = float(np.sum(raw_vals)) or 1.0
    items = [
        {
            "feature": n,
            "importance": round(float(v), 5),
            "normalized_pct": round(float(v / total * 100), 2),
        }
        for n, v in zip(names, raw_vals)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items


class ModelExplainer:
    """Computes global and per-prediction SHAP explanations when SHAP supports the estimator."""

    def __init__(self, pipeline: Any, background_X: Optional[pd.DataFrame] = None) -> None:
        self.pipeline = pipeline
        self.preprocessor = pipeline.named_steps["preprocessor"]
        self.estimator = pipeline.named_steps["classifier"]
        self.feature_names = get_transformed_feature_names(pipeline)
        self.explainer = None
        self.explainer_type = "unavailable"
        self._init_explainer(background_X)

    def _init_explainer(self, background_X: Optional[pd.DataFrame]) -> None:
        try:
            import shap

            est_name = self.estimator.__class__.__name__.lower()
            if any(k in est_name for k in ["xgb", "randomforest", "decisiontree", "gradientboost"]):
                self.explainer = shap.TreeExplainer(self.estimator)
                self.explainer_type = "TreeExplainer"
            elif "logistic" in est_name and background_X is not None:
                bg_trans = self.preprocessor.transform(background_X.sample(min(200, len(background_X)), random_state=42))
                if hasattr(bg_trans, "toarray"):
                    bg_trans = bg_trans.toarray()
                self.explainer = shap.LinearExplainer(self.estimator, bg_trans)
                self.explainer_type = "LinearExplainer"
        except Exception as exc:
            logger.warning("SHAP explainer initialization skipped: %s", exc)
            self.explainer = None
            self.explainer_type = "unavailable"

    def _normalize_shap_array(self, shap_values: Any, n_samples: int, n_features: int) -> np.ndarray:
        """Normalize SHAP outputs across versions to shape (n_classes, n_samples, n_features)."""
        if isinstance(shap_values, list):
            return np.asarray(shap_values, dtype=float)
        arr = np.asarray(shap_values, dtype=float)
        if arr.ndim == 3:
            # SHAP >= 0.45 commonly returns (n_samples, n_features, n_classes)
            if arr.shape[0] == n_samples and arr.shape[1] == n_features:
                return np.transpose(arr, (2, 0, 1))
            return arr
        if arr.ndim == 2:
            return arr[np.newaxis, :, :]
        raise ValueError(f"Unexpected SHAP array shape: {arr.shape}")

    def global_importance(self, X_sample: pd.DataFrame, max_samples: int = 500) -> List[Dict[str, Any]]:
        """Compute mean absolute SHAP contribution across all classes on a sample."""
        if self.explainer is None:
            return []
        try:
            subset = X_sample.sample(min(max_samples, len(X_sample)), random_state=42)
            X_trans = self.preprocessor.transform(subset)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            X_trans = np.asarray(X_trans, dtype=float)

            raw_shap = self.explainer.shap_values(X_trans)
            arr = self._normalize_shap_array(raw_shap, X_trans.shape[0], X_trans.shape[1])
            # Mean |SHAP| over classes and samples
            mean_abs = np.mean(np.abs(arr), axis=(0, 1))

            names = self.feature_names if len(self.feature_names) == len(mean_abs) else [
                f"feature_{i}" for i in range(len(mean_abs))
            ]
            items = [
                {"feature": n, "mean_abs_shap": round(float(v), 5)}
                for n, v in zip(names, mean_abs)
            ]
            items.sort(key=lambda x: x["mean_abs_shap"], reverse=True)
            return items
        except Exception as exc:
            logger.warning("Global SHAP calculation failed: %s", exc)
            return []

    def explain_instance(
        self,
        X_row: pd.DataFrame,
        predicted_class_idx: int,
        top_k: int = 8,
    ) -> Dict[str, Any]:
        """Compute local feature attributions for the predicted class of one student row."""
        if self.explainer is None:
            return {
                "method": "native_importance_fallback",
                "available": False,
                "top_contributors": [],
            }
        try:
            X_trans = self.preprocessor.transform(X_row)
            if hasattr(X_trans, "toarray"):
                X_trans = X_trans.toarray()
            X_trans = np.asarray(X_trans, dtype=float)

            raw_shap = self.explainer.shap_values(X_trans)
            arr = self._normalize_shap_array(raw_shap, X_trans.shape[0], X_trans.shape[1])
            cls_idx = min(max(0, predicted_class_idx), arr.shape[0] - 1)
            row_vals = arr[cls_idx, 0, :]

            names = self.feature_names if len(self.feature_names) == len(row_vals) else [
                f"feature_{i}" for i in range(len(row_vals))
            ]
            contributors = []
            for name, val in zip(names, row_vals):
                v = float(val)
                if not np.isfinite(v):
                    continue
                contributors.append(
                    {
                        "feature": name,
                        "shap_value": round(v, 5),
                        "direction": "increases_predicted_risk_class" if v >= 0 else "decreases_predicted_risk_class",
                        "abs_impact": round(abs(v), 5),
                    }
                )
            contributors.sort(key=lambda x: x["abs_impact"], reverse=True)
            return {
                "method": f"SHAP ({self.explainer_type})",
                "available": True,
                "explained_class_index": cls_idx,
                "top_contributors": contributors[:top_k],
            }
        except Exception as exc:
            logger.warning("Local SHAP explanation failed: %s", exc)
            return {
                "method": "unavailable",
                "available": False,
                "error": str(exc),
                "top_contributors": [],
            }
