"""FastAPI route definitions for StudentMind AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse

from app.api.schemas import (
    HealthResponse,
    HumanEvalInterventionRequest,
    HumanEvalPostTestRequest,
    HumanEvalPreTestRequest,
    PredictionDiagnosisResponse,
    StudentAssessmentRequest,
)
from app.api.service import service
from ml.config import FIGURES_DIR
from ml.evaluation.question_bank import get_public_question_bank
from ml.training.model_registry import ModelUnavailableError

router = APIRouter()

ALLOWED_FIGURES = {
    "model_comparison.png",
    "confusion_matrix.png",
    "feature_importance.png",
    "shap_summary.png",
    "class_distribution.png",
    "eda_score_vs_risk.png",
}


@router.get("/health", response_model=HealthResponse)
def health_check() -> Dict[str, Any]:
    return service.health_status()


@router.post("/predict", response_model=PredictionDiagnosisResponse)
def predict_student(request: StudentAssessmentRequest) -> Dict[str, Any]:
    try:
        return service.predict_and_diagnose(request.model_dump())
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@router.get("/model-info")
def model_info() -> Dict[str, Any]:
    try:
        return service.get_model_info()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/model-metrics")
def model_metrics() -> Dict[str, Any]:
    try:
        return service.get_model_metrics()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc


@router.get("/sample-scenarios")
def sample_scenarios() -> Dict[str, Any]:
    return {
        "note": "SYNTHETIC DEMO INPUTS ONLY — strictly for interactive UI testing, never mixed with OULAD training/test metrics.",
        "scenarios": service.get_sample_scenarios(),
    }


@router.get("/figures/{filename}")
def get_figure(filename: str) -> FileResponse:
    if filename not in ALLOWED_FIGURES:
        raise HTTPException(status_code=404, detail=f"Figure '{filename}' not found.")
    file_path: Path = FIGURES_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"Figure '{filename}' has not been generated yet.")
    return FileResponse(file_path, media_type="image/png")


@router.get("/research-audit")
def research_audit() -> Dict[str, Any]:
    try:
        return service.get_research_audit()
    except ModelUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audit error: {exc}") from exc


# ── Human Evaluation & Learning Gain Endpoints ───────────────────────────────


@router.get("/human-eval/question-bank")
def human_eval_question_bank() -> Dict[str, Any]:
    return {
        "source": "Manually authored, verified CS assessment bank (zero LLM generation).",
        "topics": get_public_question_bank(),
    }


@router.post("/human-eval/pre-test")
def human_eval_pre_test(request: HumanEvalPreTestRequest) -> Dict[str, Any]:
    try:
        return service.human_eval.record_pre_test(
            participant_id=request.participant_id,
            consent_given=request.consent_given,
            subject=request.subject,
            topic=request.topic,
            topic_id=request.topic_id,
            answers=request.answers,
            manual_score=request.manual_score,
            is_synthetic=request.is_synthetic,
            recommendations_provided=request.recommendations_provided,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/human-eval/intervention")
def human_eval_intervention(request: HumanEvalInterventionRequest) -> Dict[str, Any]:
    try:
        return service.human_eval.record_intervention(
            evaluation_id=request.evaluation_id,
            recommendations_provided=request.recommendations_provided,
            intervention_completed=request.intervention_completed,
            intervention_duration_minutes=request.intervention_duration_minutes,
            intervention_notes=request.intervention_notes,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/human-eval/post-test")
def human_eval_post_test(request: HumanEvalPostTestRequest) -> Dict[str, Any]:
    try:
        return service.human_eval.record_post_test(
            evaluation_id=request.evaluation_id,
            answers=request.answers,
            manual_score=request.manual_score,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/human-eval/records")
def human_eval_records(cohort: str = Query("all", pattern="^(all|real|synthetic)$")) -> Dict[str, Any]:
    return {
        "cohort": cohort,
        "records": service.human_eval.list_records(cohort=cohort),
    }


@router.get("/human-eval/analytics")
def human_eval_analytics() -> Dict[str, Any]:
    return service.human_eval.get_analytics()


@router.get("/human-eval/report", response_model=None)
def human_eval_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    cohort: str = Query("real", pattern="^(real|synthetic|all)$"),
):
    if format == "csv":
        csv_text = service.human_eval.export_report_csv(cohort=cohort)
        return PlainTextResponse(
            content=csv_text,
            media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="studentmind_human_eval_{cohort}.csv"'},
        )
    analytics = service.human_eval.get_analytics()
    return JSONResponse(
        content=analytics,
        headers={"Content-Disposition": 'attachment; filename="studentmind_human_eval_report.json"'},
    )


@router.delete("/human-eval/synthetic")
def human_eval_clear_synthetic() -> Dict[str, Any]:
    deleted = service.human_eval.clear_synthetic_records()
    return {"deleted_synthetic_records": deleted}
