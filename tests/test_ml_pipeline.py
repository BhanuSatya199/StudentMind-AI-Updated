"""Tests for trained ML models, evaluation metrics, figures, and SHAP explainability."""

from __future__ import annotations

import json

from ml.config import (
    ALL_MODELS_DIR,
    BEST_MODEL_FILE,
    FIGURES_DIR,
    METRICS_DIR,
    MODEL_METADATA_FILE,
)
from ml.prediction.predictor import RiskPredictor


def test_all_four_models_trained_and_saved() -> None:
    for slug in ["logistic_regression", "decision_tree", "random_forest", "xgboost"]:
        assert (ALL_MODELS_DIR / f"{slug}.joblib").exists(), f"Missing candidate model: {slug}"
    assert BEST_MODEL_FILE.exists()
    assert MODEL_METADATA_FILE.exists()


def test_evaluation_metrics_are_real_and_complete() -> None:
    comp = json.loads((METRICS_DIR / "model_comparison.json").read_text(encoding="utf-8"))
    assert len(comp["models"]) == 4

    for m in comp["models"]:
        tm = m["test_metrics"]
        assert 0.0 <= tm["accuracy"] <= 1.0
        assert 0.0 <= tm["precision_macro"] <= 1.0
        assert 0.0 <= tm["recall_macro"] <= 1.0
        assert 0.0 <= tm["f1_macro"] <= 1.0
        assert 0.0 <= tm["f1_weighted"] <= 1.0
        assert len(tm["confusion_matrix"]) == 3
        assert all(len(row) == 3 for row in tm["confusion_matrix"])


def test_required_figures_generated() -> None:
    expected = [
        "class_distribution.png",
        "eda_score_vs_risk.png",
        "model_comparison.png",
        "confusion_matrix.png",
        "feature_importance.png",
    ]
    for fig in expected:
        p = FIGURES_DIR / fig
        assert p.exists() and p.stat().st_size > 1000, f"Figure missing or empty: {fig}"


def test_predictor_inference_and_explainability() -> None:
    predictor = RiskPredictor()
    payload = {
        "student_id": "TEST-1",
        "course": "BBB",
        "subject": "DBMS",
        "assignment_scores": [88, 90, 86, 92],
        "quiz_scores": [85, 89, 91],
        "avg_assessment_score": 88.7,
        "number_of_attempts": 7,
        "practice_frequency": 5.5,
        "previous_assessment_performance": 85.0,
    }
    res = predictor.predict(payload)
    assert res["predicted_risk_category"] in {"Low", "Medium", "High"}
    assert 0.0 <= res["prediction_confidence"] <= 1.0
    assert abs(sum(res["class_probabilities"].values()) - 1.0) < 0.01
    assert res["inference_latency_ms"] >= 0.0
    assert res["explainability"]["available"] is True
    assert len(res["explainability"]["top_contributors"]) > 0
