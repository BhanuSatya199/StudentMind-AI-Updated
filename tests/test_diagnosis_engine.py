"""Tests for the evidence-based diagnosis engine (all 4 problem categories)."""

from __future__ import annotations

from ml.prediction.diagnosis_engine import diagnose_student

FAKE_ML = {
    "model_name": "XGBoost",
    "predicted_risk_category": "Medium",
    "prediction_confidence": 0.72,
}


def test_good_performance_triggers_no_problems() -> None:
    payload = {
        "student_id": "S1",
        "course": "BBB",
        "subject": "DBMS",
        "assignment_scores": [90, 92],
        "quiz_scores": [88, 91],
        "avg_assessment_score": 90.2,
        "number_of_attempts": 4,
        "correct_answers": 28,
        "incorrect_answers": 2,
        "practice_frequency": 6.0,
        "previous_assessment_performance": 89.0,
        "topic_records": [
            {"topic_name": "SQL", "questions_attempted": 15, "correct_answers": 14, "incorrect_answers": 1},
            {"topic_name": "ER Modeling", "questions_attempted": 15, "correct_answers": 14, "incorrect_answers": 1},
        ],
    }
    diag = diagnose_student(payload, FAKE_ML)
    assert diag["problem_categories"] == []
    assert diag["weak_topics"] == []
    assert diag["diagnostic_severity"] == "Low"


def test_all_four_problem_categories_detected_with_evidence() -> None:
    payload = {
        "student_id": "S2",
        "course": "DDD",
        "subject": "DBMS",
        "assignment_scores": [72, 48],
        "quiz_scores": [42, 45],
        "avg_assessment_score": 51.8,
        "number_of_attempts": 5,
        "correct_answers": 10,
        "incorrect_answers": 16,
        "practice_frequency": 1.2,
        "previous_assessment_performance": 74.0,
        "topic_records": [
            {"topic_name": "Normalization", "questions_attempted": 12, "correct_answers": 4, "incorrect_answers": 8},
            {"topic_name": "SQL Joins", "questions_attempted": 14, "correct_answers": 6, "incorrect_answers": 8},
        ],
    }
    diag = diagnose_student(payload, FAKE_ML)
    cats = set(diag["problem_categories"])
    assert "Topic Weakness" in cats
    assert "Repeated Mistakes" in cats
    assert "Inconsistent Practice" in cats
    assert "Revision Requirement" in cats
    assert len(diag["weak_topics"]) == 2
    assert diag["diagnostic_severity"] == "High"
    assert all(r["linked_evidence"] for r in diag["recommendations"])
    assert "separate" in diag["separation_notice"].lower()
