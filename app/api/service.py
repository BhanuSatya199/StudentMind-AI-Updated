"""Service layer bridging FastAPI endpoints, the trained ML model, and the diagnosis engine."""

from __future__ import annotations

import json
import threading
import time
from typing import Any, Dict, List

from ml.config import METRICS_DIR, SAMPLE_DATA_DIR
from ml.evaluation.human_evaluation import HumanEvaluationStore
from ml.evaluation.research_audit import build_research_audit
from ml.prediction.diagnosis_engine import diagnose_student
from ml.prediction.predictor import RiskPredictor
from ml.training.model_registry import ModelUnavailableError, is_model_available, load_model_metadata


class DiagnosisService:
    """Thread-safe lazy loader around RiskPredictor, Diagnosis Engine, and Human Eval Store."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._predictor: RiskPredictor | None = None
        self.human_eval = HumanEvaluationStore()

    def get_predictor(self, force_reload: bool = False) -> RiskPredictor:
        with self._lock:
            if self._predictor is None or force_reload:
                self._predictor = RiskPredictor()
            return self._predictor

    def health_status(self) -> Dict[str, Any]:
        if not is_model_available():
            return {
                "status": "degraded",
                "service": "StudentMind AI ML API",
                "model_loaded": False,
                "model_name": None,
                "model_version": None,
                "detail": (
                    "Trained ML model artifact is missing. "
                    "Run `python -m ml.training.train_models` before calling /predict."
                ),
            }
        try:
            predictor = self.get_predictor()
            return {
                "status": "healthy",
                "service": "StudentMind AI ML API",
                "model_loaded": True,
                "model_name": predictor.model_name,
                "model_version": predictor.model_version,
                "detail": "Model loaded and ready for inference.",
            }
        except Exception as exc:
            return {
                "status": "degraded",
                "service": "StudentMind AI ML API",
                "model_loaded": False,
                "model_name": None,
                "model_version": None,
                "detail": f"Failed to load model artifact: {exc}",
            }

    def predict_and_diagnose(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        t0 = time.perf_counter()
        pipeline_trace: List[Dict[str, Any]] = [
            {
                "stage": "1. Input Validation",
                "component": "FastAPI + Pydantic v2",
                "status": "ok",
                "detail": "Validated student metadata, score ranges, and topic counts.",
            }
        ]

        t_load = time.perf_counter()
        predictor = self.get_predictor()
        load_ms = round((time.perf_counter() - t_load) * 1000.0, 2)

        ml_prediction = predictor.predict(payload)
        pipeline_trace.append(
            {
                "stage": "2. Feature Engineering",
                "component": "RiskPredictor.build_feature_row",
                "status": "ok",
                "latency_ms": load_ms,
                "detail": f"Built {len(ml_prediction['feature_transparency']['features_used'])} OULAD-aligned features.",
            }
        )
        pipeline_trace.append(
            {
                "stage": "3. ML Risk Prediction",
                "component": f"{ml_prediction['model_name']} (v{ml_prediction['model_version']})",
                "status": "ok",
                "latency_ms": ml_prediction["inference_latency_ms"],
                "detail": f"Predicted {ml_prediction['predicted_risk_category']} ({ml_prediction['prediction_confidence'] * 100:.1f}% prob).",
            }
        )
        shap_meta = ml_prediction.get("explainability", {})
        pipeline_trace.append(
            {
                "stage": "4. SHAP Explainability",
                "component": shap_meta.get("method", "SHAP"),
                "status": "ok" if shap_meta.get("available") else "unavailable",
                "detail": f"{len(shap_meta.get('top_contributors', []))} local feature attributions computed.",
            }
        )

        t_diag = time.perf_counter()
        diagnosis = diagnose_student(payload, ml_prediction)
        diag_ms = round((time.perf_counter() - t_diag) * 1000.0, 2)
        pipeline_trace.append(
            {
                "stage": "5. Topic-Level Diagnosis",
                "component": "diagnosis_engine.diagnose_student",
                "status": "ok",
                "latency_ms": diag_ms,
                "detail": f"{len(diagnosis['findings'])} finding(s) across {len(diagnosis['problem_categories'])} category(ies).",
            }
        )
        pipeline_trace.append(
            {
                "stage": "6. Personalized Recommendations",
                "component": "Evidence-Linked Action Mapper",
                "status": "ok",
                "detail": f"{len(diagnosis['recommendations'])} evidence-linked recommendation(s) generated.",
            }
        )

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "student_id": payload["student_id"],
            "course": payload["course"],
            "subject": payload["subject"],
            "ml_prediction": ml_prediction,
            "diagnosis": diagnosis,
            "pipeline_trace": pipeline_trace,
            "total_api_latency_ms": total_ms,
        }

    def get_research_audit(self) -> Dict[str, Any]:
        audit_path = METRICS_DIR / "research_audit.json"
        if audit_path.exists():
            return json.loads(audit_path.read_text(encoding="utf-8"))
        return build_research_audit()

    def get_model_info(self) -> Dict[str, Any]:
        metadata = load_model_metadata()
        return {
            "project": metadata.get("project", "StudentMind AI"),
            "model_version": metadata.get("model_version"),
            "trained_at_utc": metadata.get("trained_at_utc"),
            "selected_model_name": metadata.get("selected_model_name"),
            "selected_model_slug": metadata.get("selected_model_slug"),
            "selection_criterion": metadata.get("selection_criterion"),
            "imbalance_strategy": metadata.get("imbalance_strategy"),
            "class_labels": metadata.get("class_labels"),
            "target_mapping": metadata.get("target_mapping"),
            "dataset": metadata.get("dataset"),
            "features": metadata.get("features"),
            "shap_available": metadata.get("shap_available"),
            "shap_explainer_type": metadata.get("shap_explainer_type"),
        }

    def get_model_metrics(self) -> Dict[str, Any]:
        comp_path = METRICS_DIR / "model_comparison.json"
        metadata = load_model_metadata()
        if not comp_path.exists():
            raise ModelUnavailableError("Model comparison metrics file not found.")
        comparison = json.loads(comp_path.read_text(encoding="utf-8"))
        return {
            "model_version": metadata.get("model_version"),
            "selected_model_name": metadata.get("selected_model_name"),
            "selection_criterion": metadata.get("selection_criterion"),
            "best_model_cv_summary": metadata.get("best_model_cv_summary"),
            "best_model_test_metrics": metadata.get("best_model_test_metrics"),
            "models_compared": metadata.get("models_compared"),
            "feature_importance": metadata.get("feature_importance"),
            "shap_global_importance": metadata.get("shap_global_importance"),
            "ablation_coursework_only": metadata.get("ablation_coursework_only"),
            "split_manifest": comparison.get("split_manifest"),
            "feature_selection_summary": comparison.get("feature_selection_summary"),
            "available_figures": [
                "model_comparison.png",
                "confusion_matrix.png",
                "feature_importance.png",
                "shap_summary.png",
                "class_distribution.png",
                "eda_score_vs_risk.png",
            ],
        }

    def get_sample_scenarios(self) -> List[Dict[str, Any]]:
        path = SAMPLE_DATA_DIR / "demo_scenarios.json"
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8"))


service = DiagnosisService()
