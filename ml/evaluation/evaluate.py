"""Comprehensive evaluation metrics for multi-class academic risk classification."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml.config import CLASS_LABELS, CLASS_ORDER


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray | None = None,
) -> Dict[str, Any]:
    """Compute full evaluation suite with per-class metrics and confusion matrix."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    acc = float(accuracy_score(y_true, y_pred))
    prec_macro = float(precision_score(y_true, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, y_pred, labels=CLASS_ORDER, zero_division=0
    )

    per_class: Dict[str, Dict[str, Any]] = {}
    for idx, label in enumerate(CLASS_LABELS):
        per_class[label] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1_score": round(float(f_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }

    metrics: Dict[str, Any] = {
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "confusion_matrix": cm.tolist(),
        "class_labels": list(CLASS_LABELS),
        "per_class": per_class,
        "roc_auc_ovr_macro": None,
        "log_loss": None,
        "mean_max_confidence": None,
    }

    if y_proba is not None:
        y_proba = np.asarray(y_proba, dtype=np.float64)
        row_sums = y_proba.sum(axis=1, keepdims=True)
        y_proba = np.divide(y_proba, row_sums, out=y_proba, where=row_sums > 0)
        try:
            metrics["roc_auc_ovr_macro"] = round(
                float(roc_auc_score(y_true, y_proba, multi_class="ovr", average="macro", labels=CLASS_ORDER)),
                4,
            )
        except ValueError:
            metrics["roc_auc_ovr_macro"] = None
        try:
            metrics["log_loss"] = round(float(log_loss(y_true, y_proba, labels=CLASS_ORDER)), 4)
        except ValueError:
            metrics["log_loss"] = None
        metrics["mean_max_confidence"] = round(float(np.mean(np.max(y_proba, axis=1))), 4)

    return metrics


def summarize_cv_scores(cv_results: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Summarize cross-validation fold scores into mean and std."""
    summary: Dict[str, Dict[str, float]] = {}
    metric_keys = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted"]
    for key in metric_keys:
        arr = cv_results.get(f"test_{key}")
        if arr is not None:
            summary[key] = {
                "mean": round(float(np.mean(arr)), 4),
                "std": round(float(np.std(arr)), 4),
                "folds": [round(float(v), 4) for v in arr],
            }
    return summary
