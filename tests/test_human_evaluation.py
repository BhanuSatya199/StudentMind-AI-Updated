"""Tests for Human Evaluation & Learning Gain Assessment module (isolated temp SQLite DB)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from app.api.main import app
from ml.evaluation.human_evaluation import HumanEvaluationStore
from ml.evaluation.question_bank import QUESTION_BANK, get_public_question_bank


def test_public_question_bank_hides_answer_keys() -> None:
    topics = get_public_question_bank()
    assert len(topics) >= 3
    for t in topics:
        for phase in ("pre_test", "post_test"):
            assert len(t[phase]) == 5
            for q in t[phase]:
                assert "correct_index" not in q


def test_consent_and_anonymization_enforced(tmp_path) -> None:
    store = HumanEvaluationStore(db_path=tmp_path / "test_study.db")

    with pytest.raises(ValueError, match="consent"):
        store.record_pre_test(
            participant_id="SYN-1",
            consent_given=False,
            subject="DBMS",
            topic="Normalization",
            manual_score=50,
            is_synthetic=True,
        )

    with pytest.raises(ValueError, match="anonymized"):
        store.record_pre_test(
            participant_id="student@college.edu",
            consent_given=True,
            subject="DBMS",
            topic="Normalization",
            manual_score=50,
            is_synthetic=True,
        )


def test_full_pre_intervention_post_and_stats_using_synthetic_data(tmp_path) -> None:
    store = HumanEvaluationStore(db_path=tmp_path / "test_study.db")
    bank_item = QUESTION_BANK["dbms_normalization"]

    # Record 4 clearly labelled SYNTHETIC participants with paired gains
    synthetic_pairs = [
        ("SYN-001", 40.0, 80.0),
        ("SYN-002", 20.0, 60.0),
        ("SYN-003", 60.0, 80.0),
        ("SYN-004", 40.0, 100.0),
    ]
    for pid, pre_s, post_s in synthetic_pairs:
        rec = store.record_pre_test(
            participant_id=pid,
            consent_given=True,
            subject="DBMS",
            topic="Normalization",
            manual_score=pre_s,
            is_synthetic=True,
        )
        assert rec["status"] == "pre_test_done"
        rec = store.record_intervention(
            evaluation_id=rec["id"],
            recommendations_provided=["Target conceptual remediation in Normalization"],
            intervention_completed=True,
            intervention_duration_minutes=45,
            intervention_notes="Synthetic verification run.",
        )
        assert rec["status"] == "intervention_done"
        rec = store.record_post_test(evaluation_id=rec["id"], manual_score=post_s)
        assert rec["status"] == "completed"
        assert rec["learning_gain"] == post_s - pre_s

    # Test deterministic grading via verified question bank too
    perfect_pre = {q["id"]: q["correct_index"] for q in bank_item["pre_test"]}
    perfect_post = {q["id"]: q["correct_index"] for q in bank_item["post_test"]}
    graded_rec = store.record_pre_test(
        participant_id="SYN-BANK",
        consent_given=True,
        subject="Database Management Systems",
        topic="Normalization & SQL",
        topic_id="dbms_normalization",
        answers=perfect_pre,
        is_synthetic=True,
    )
    assert graded_rec["pre_test_score"] == 100.0
    graded_done = store.record_post_test(evaluation_id=graded_rec["id"], answers=perfect_post)
    assert graded_done["post_test_score"] == 100.0
    assert graded_done["learning_gain"] == 0.0
    # Hake's normalized gain is mathematically undefined when pre == 100
    assert graded_done["normalized_gain_hake"] is None

    analytics = store.get_analytics()
    # CRITICAL RESEARCH INTEGRITY: real cohort must remain 0 and PENDING!
    assert analytics["study_status"] == "PENDING"
    assert analytics["real_study"]["participants_total"] == 0
    assert analytics["real_study"]["completed_evaluations"] == 0

    synth = analytics["synthetic_demo"]
    assert synth["participants_total"] == 5
    assert synth["completed_evaluations"] == 5
    assert synth["learning_gain_distribution"]["mean"] == 32.0
    assert synth["statistical_tests"]["eligible"] is True
    assert synth["statistical_tests"]["paired_t_test"]["t_statistic"] > 0
    assert synth["statistical_tests"]["paired_t_test"]["p_value"] < 0.05
    assert synth["statistical_tests"]["cohens_dz"] > 0

    csv_text = store.export_report_csv(cohort="synthetic")
    assert "SYN-001" in csv_text
    assert "learning_gain" in csv_text

    real_csv = store.export_report_csv(cohort="real")
    assert "SYN-001" not in real_csv


def test_human_eval_api_endpoints_and_cleanup() -> None:
    client = TestClient(app)

    qb = client.get("/human-eval/question-bank")
    assert qb.status_code == 200
    assert len(qb.json()["topics"]) >= 3

    # Missing consent -> 422
    bad = client.post(
        "/human-eval/pre-test",
        json={
            "participant_id": "API-SYN-BAD",
            "consent_given": False,
            "subject": "DBMS",
            "topic": "SQL",
            "manual_score": 50,
            "is_synthetic": True,
        },
    )
    assert bad.status_code == 422

    # Valid synthetic round-trip via live API
    pre = client.post(
        "/human-eval/pre-test",
        json={
            "participant_id": "API-SYN-TMP",
            "consent_given": True,
            "subject": "DBMS",
            "topic": "SQL",
            "manual_score": 45,
            "is_synthetic": True,
        },
    )
    assert pre.status_code == 200
    eval_id = pre.json()["id"]

    try:
        iv = client.post(
            "/human-eval/intervention",
            json={
                "evaluation_id": eval_id,
                "recommendations_provided": ["Practice SQL Joins"],
                "intervention_completed": True,
                "intervention_duration_minutes": 30,
                "intervention_notes": "Automated test",
            },
        )
        assert iv.status_code == 200

        post = client.post(
            "/human-eval/post-test",
            json={"evaluation_id": eval_id, "manual_score": 80},
        )
        assert post.status_code == 200
        assert post.json()["learning_gain"] == 35.0

        an = client.get("/human-eval/analytics")
        assert an.status_code == 200
        assert an.json()["study_status"] == "PENDING"
        assert an.json()["real_study"]["participants_total"] == 0

        rep_csv = client.get("/human-eval/report?format=csv&cohort=synthetic")
        assert rep_csv.status_code == 200
        assert "API-SYN-TMP" in rep_csv.text
    finally:
        # Clean up synthetic test entry so repository DB remains spotless
        cleaned = client.delete("/human-eval/synthetic")
        assert cleaned.status_code == 200
