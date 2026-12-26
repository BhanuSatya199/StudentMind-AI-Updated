"""End-to-end tests for FastAPI endpoints, validation, and missing-model handling."""

from __future__ import annotations

from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api.main import app
from ml.training.model_registry import ModelUnavailableError

client = TestClient(app)


def test_health_endpoint() -> None:
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["model_version"] is not None


def test_model_info_and_metrics_endpoints() -> None:
    info_res = client.get("/model-info")
    assert info_res.status_code == 200
    assert info_res.json()["selected_model_name"] in {
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    }

    metrics_res = client.get("/model-metrics")
    assert metrics_res.status_code == 200
    body = metrics_res.json()
    assert len(body["models_compared"]) == 4
    assert body["best_model_test_metrics"]["accuracy"] > 0.0


def test_predict_all_sample_scenarios() -> None:
    scenarios_res = client.get("/sample-scenarios")
    assert scenarios_res.status_code == 200
    scenarios = scenarios_res.json()["scenarios"]
    assert len(scenarios) == 5

    for sc in scenarios:
        res = client.post("/predict", json=sc["payload"])
        assert res.status_code == 200, f"Scenario {sc['id']} failed: {res.text}"
        data = res.json()
        assert data["ml_prediction"]["predicted_risk_category"] in {"Low", "Medium", "High"}
        assert data["diagnosis"]["separation_notice"]


def test_invalid_input_returns_422() -> None:
    bad_payload = {
        "student_id": "BAD-1",
        "course": "BBB",
        "subject": "DBMS",
        "assignment_scores": [125],  # out of range 0-100
        "practice_frequency": 3.0,
    }
    res = client.post("/predict", json=bad_payload)
    assert res.status_code == 422

    bad_topic = {
        "student_id": "BAD-2",
        "course": "BBB",
        "subject": "DBMS",
        "assignment_scores": [70],
        "practice_frequency": 3.0,
        "topic_records": [
            {"topic_name": "SQL", "questions_attempted": 5, "correct_answers": 4, "incorrect_answers": 4}
        ],
    }
    res2 = client.post("/predict", json=bad_topic)
    assert res2.status_code == 422


def test_missing_model_returns_503_never_fakes() -> None:
    with patch("app.api.service.service.get_predictor", side_effect=ModelUnavailableError("No model found.")):
        res = client.post(
            "/predict",
            json={
                "student_id": "MISS-1",
                "course": "BBB",
                "subject": "DBMS",
                "assignment_scores": [75],
                "practice_frequency": 3.0,
            },
        )
        assert res.status_code == 503
        assert "No model found" in res.json()["detail"]


def test_figure_endpoint_and_path_traversal_guard() -> None:
    ok_res = client.get("/figures/model_comparison.png")
    assert ok_res.status_code == 200
    assert ok_res.headers["content-type"] == "image/png"

    bad_res = client.get("/figures/not_allowed.png")
    assert bad_res.status_code == 404
