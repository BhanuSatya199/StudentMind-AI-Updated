"""Integration tests for end-to-end pipeline trace, research audit, and LLM non-applicability."""

from __future__ import annotations

import re
from pathlib import Path

from fastapi.testclient import TestClient

from app.api.main import app
from ml.config import PROJECT_ROOT

client = TestClient(app)


def test_predict_returns_complete_connected_pipeline_trace() -> None:
    payload = {
        "student_id": "INT-001",
        "course": "DDD",
        "subject": "Database Management Systems",
        "assignment_scores": [74, 68, 70],
        "quiz_scores": [62, 58],
        "avg_assessment_score": 66.4,
        "number_of_attempts": 5,
        "correct_answers": 14,
        "incorrect_answers": 11,
        "practice_frequency": 3.0,
        "previous_assessment_performance": 76.0,
        "topic_records": [
            {"topic_name": "Normalization", "questions_attempted": 12, "correct_answers": 5, "incorrect_answers": 7},
            {"topic_name": "SQL Queries", "questions_attempted": 13, "correct_answers": 9, "incorrect_answers": 4},
        ],
    }
    res = client.post("/predict", json=payload)
    assert res.status_code == 200
    body = res.json()

    trace = body["pipeline_trace"]
    assert len(trace) == 6
    assert all(step["status"] == "ok" for step in trace)
    stages = [step["stage"] for step in trace]
    assert "1. Input Validation" in stages
    assert "3. ML Risk Prediction" in stages
    assert "4. SHAP Explainability" in stages
    assert "5. Topic-Level Diagnosis" in stages
    assert "6. Personalized Recommendations" in stages

    assert body["ml_prediction"]["predicted_risk_category"] in {"Low", "Medium", "High"}
    assert body["ml_prediction"]["explainability"]["available"] is True
    assert len(body["diagnosis"]["recommendations"]) > 0


def test_research_audit_endpoint() -> None:
    res = client.get("/research-audit")
    assert res.status_code == 200
    data = res.json()

    assert data["validation_integrity"]["student_overlap_count"] == 0
    assert data["ablation_study"]["delta_vle_added"]["f1_macro"] > 0
    assert len(data["per_class_model_comparison"]) == 4

    rec_eval = data["recommendation_evaluation"]
    assert rec_eval["diagnosis_coverage_rate"] == 1.0
    assert rec_eval["findings_evidence_traceability_rate"] == 1.0
    assert rec_eval["recommendations_evidence_traceability_rate"] == 1.0
    assert rec_eval["recommendation_consistency_rate"] == 1.0
    assert rec_eval["topic_relevance_rate"] == 1.0
    assert rec_eval["recommendation_usefulness_human_rating"] == "PENDING_HUMAN_VALIDATION"

    assert data["llm_validation_status"]["status"] == "NOT_APPLICABLE"
    assert data["llm_validation_status"]["llm_used"] is False


def test_no_llm_dependency_in_codebase() -> None:
    """Confirm Issue 4 is legitimately NOT APPLICABLE: zero Gemini/OpenAI/LLM imports or packages."""
    import ast

    banned_modules = {
        "openai",
        "anthropic",
        "groq",
        "langchain",
        "langchain_core",
        "langchain_community",
        "google.genai",
        "google.generativeai",
        "google_genai",
    }
    banned_pkg_re = re.compile(
        r"\b(google-genai|google-generativeai|openai|anthropic|groq|langchain|chatgpt)\b", re.I
    )

    # 1. Check declared dependencies
    for dep_file in (PROJECT_ROOT / "requirements.txt", PROJECT_ROOT / "app" / "frontend" / "package.json"):
        assert not banned_pkg_re.search(dep_file.read_text(encoding="utf-8")), (
            f"LLM package found in {dep_file.name}"
        )

    # 2. Check actual Python imports via AST (avoids false positives on documentation strings)
    py_hits = []
    for folder in ("app/api", "ml"):
        for f in (PROJECT_ROOT / folder).rglob("*.py"):
            tree = ast.parse(f.read_text(encoding="utf-8"), filename=str(f))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(alias.name == b or alias.name.startswith(b + ".") for b in banned_modules):
                            py_hits.append(f"{f.relative_to(PROJECT_ROOT)}:{alias.name}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    if any(node.module == b or node.module.startswith(b + ".") for b in banned_modules):
                        py_hits.append(f"{f.relative_to(PROJECT_ROOT)}:{node.module}")

    # 3. Check JS/JSX import lines
    js_import_re = re.compile(r'^\s*import\s+.*["\'](.*(openai|anthropic|groq|langchain|genai|generative-ai).*)["\']', re.I | re.M)
    js_hits = []
    for f in (PROJECT_ROOT / "app" / "frontend" / "src").rglob("*"):
        if f.is_file() and f.suffix in {".js", ".jsx"}:
            if js_import_re.search(f.read_text(encoding="utf-8", errors="ignore")):
                js_hits.append(str(f.relative_to(PROJECT_ROOT)))

    assert not py_hits, f"Unexpected LLM Python imports found: {py_hits}"
    assert not js_hits, f"Unexpected LLM JS imports found: {js_hits}"
