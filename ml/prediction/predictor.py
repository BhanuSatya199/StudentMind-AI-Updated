"""Real ML inference wrapper for StudentMind AI."""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from ml.config import CLASS_NAMES, DEFAULT_VLE_MAPPING_NOTE
from ml.explainability.explainer import ModelExplainer
from ml.training.model_registry import load_best_model


class RiskPredictor:
    """Loads the persisted best ML pipeline and generates real risk predictions + SHAP."""

    def __init__(self) -> None:
        self.pipeline, self.metadata = load_best_model()
        self.explainer = ModelExplainer(self.pipeline)
        self.model_name: str = self.metadata["selected_model_name"]
        self.model_version: str = self.metadata["model_version"]
        self.numeric_features: List[str] = self.metadata["features"]["numeric"]
        self.categorical_features: List[str] = self.metadata["features"]["categorical"]
        self.reference_stats: Dict[str, Any] = self.metadata.get("reference_stats", {})

    def _map_practice_to_vle(self, practice_frequency: float, avg_score: float) -> Dict[str, float]:
        """Transparently approximate OULAD VLE engagement from weekly practice frequency (0-7+ sessions/wk)."""
        p10 = float(self.reference_stats.get("vle_active_days_p10", 5.0))
        p50 = float(self.reference_stats.get("vle_active_days_p50", 40.0))
        p90 = float(self.reference_stats.get("vle_active_days_p90", 125.0))
        clicks_per_day = float(self.reference_stats.get("vle_clicks_per_active_day_median", 18.0))

        # Clamp practice frequency into realistic 0-7 sessions/week curve
        freq = max(0.0, min(7.0, float(practice_frequency)))
        ratio = freq / 7.0
        # Piecewise linear interpolation anchored at training-set VLE quantiles
        if ratio <= 0.5:
            active_days = p10 + (p50 - p10) * (ratio / 0.5) if freq > 0 else 0.0
        else:
            active_days = p50 + (p90 - p50) * ((ratio - 0.5) / 0.5)

        # Mild engagement scaling by activity depth (without leaking target)
        score_factor = 0.85 + 0.30 * (max(0.0, min(100.0, avg_score)) / 100.0)
        est_clicks_per_day = clicks_per_day * score_factor if active_days > 0 else 0.0
        total_clicks = active_days * est_clicks_per_day

        return {
            "vle_active_days": round(active_days, 1),
            "vle_total_clicks": round(total_clicks, 1),
            "vle_clicks_per_active_day": round(est_clicks_per_day, 2),
        }

    def build_feature_row(self, payload: Dict[str, Any]) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Construct the exact OULAD-aligned feature vector from validated application inputs."""
        assignment_scores: List[float] = [float(x) for x in payload.get("assignment_scores", []) if x is not None]
        quiz_scores: List[float] = [float(x) for x in payload.get("quiz_scores", []) if x is not None]
        all_scores = assignment_scores + quiz_scores

        avg_assess_input = payload.get("avg_assessment_score")
        if avg_assess_input is not None:
            avg_assessment_score = float(avg_assess_input)
        elif all_scores:
            avg_assessment_score = float(np.mean(all_scores))
        else:
            avg_assessment_score = np.nan

        avg_tma = float(np.mean(assignment_scores)) if assignment_scores else avg_assessment_score
        avg_cma = float(np.mean(quiz_scores)) if quiz_scores else avg_assessment_score

        if all_scores:
            min_score = float(np.min(all_scores))
            max_score = float(np.max(all_scores))
            score_std = float(np.std(all_scores, ddof=1)) if len(all_scores) > 1 else 0.0
        else:
            min_score = avg_assessment_score
            max_score = avg_assessment_score
            score_std = 0.0

        prev_perf = payload.get("previous_assessment_performance")
        if prev_perf is not None and np.isfinite(avg_assessment_score):
            score_trend = float(avg_assessment_score) - float(prev_perf)
        elif len(all_scores) >= 2:
            mid = len(all_scores) // 2
            score_trend = float(np.mean(all_scores[mid:]) - np.mean(all_scores[:mid]))
        else:
            score_trend = 0.0

        # Coursework counts & completion rate
        num_tma = len(assignment_scores)
        num_cma = len(quiz_scores)
        attempts = int(payload.get("number_of_attempts", max(1, num_tma + num_cma)))
        num_submitted = max(num_tma + num_cma, 0)

        course_code = str(payload.get("course", "BBB")).strip().upper()
        expected_by_mod = self.reference_stats.get("expected_coursework_by_module", {})
        expected_cw = float(
            payload.get("expected_assessments")
            or expected_by_mod.get(course_code)
            or self.reference_stats.get("global_expected_coursework_median", 10.0)
        )
        completion_rate = float(np.clip(num_submitted / expected_cw, 0.0, 1.0)) if expected_cw > 0 else 0.0

        # Transparently derive previous course attempts vs quiz retries
        num_prev_attempts = int(payload.get("previous_course_attempts", max(0, attempts - max(1, num_submitted))))
        # Clamp to realistic OULAD range (0–6)
        num_prev_attempts = max(0, min(6, num_prev_attempts))
        late_rate = float(payload.get("late_submission_rate", 0.0))
        late_rate = float(np.clip(late_rate, 0.0, 1.0))

        # Weighted coursework score (typical OULAD weights favor TMA slightly over CMA)
        if assignment_scores and quiz_scores:
            weighted_score = 0.6 * avg_tma + 0.4 * avg_cma
        else:
            weighted_score = avg_assessment_score

        # VLE mapping: use explicit VLE inputs if provided; otherwise map from practice frequency
        practice_freq = float(payload.get("practice_frequency", 3.0))
        vle_is_estimated = False
        if payload.get("vle_active_days") is not None and payload.get("vle_total_clicks") is not None:
            vle_active = float(payload["vle_active_days"])
            vle_clicks = float(payload["vle_total_clicks"])
            vle_cpd = vle_clicks / vle_active if vle_active > 0 else 0.0
        else:
            vle_is_estimated = True
            mapped_vle = self._map_practice_to_vle(
                practice_freq, avg_assessment_score if np.isfinite(avg_assessment_score) else 65.0
            )
            vle_active = mapped_vle["vle_active_days"]
            vle_clicks = mapped_vle["vle_total_clicks"]
            vle_cpd = mapped_vle["vle_clicks_per_active_day"]

        feature_dict: Dict[str, Any] = {
            "avg_tma_score": None if not np.isfinite(avg_tma) else round(avg_tma, 3),
            "avg_cma_score": None if not np.isfinite(avg_cma) else round(avg_cma, 3),
            "avg_assessment_score": None if not np.isfinite(avg_assessment_score) else round(avg_assessment_score, 3),
            "weighted_coursework_score": None if not np.isfinite(weighted_score) else round(weighted_score, 3),
            "min_assessment_score": None if not np.isfinite(min_score) else round(min_score, 3),
            "max_assessment_score": None if not np.isfinite(max_score) else round(max_score, 3),
            "score_std": round(score_std, 3),
            "score_trend": round(score_trend, 3),
            "num_assessments_submitted": int(num_submitted),
            "num_tma_submitted": int(num_tma),
            "num_cma_submitted": int(num_cma),
            "submission_completion_rate": round(completion_rate, 4),
            "late_submission_rate": round(late_rate, 4),
            "num_of_prev_attempts": int(num_prev_attempts),
            "vle_active_days": round(vle_active, 2),
            "vle_total_clicks": round(vle_clicks, 2),
            "vle_clicks_per_active_day": round(vle_cpd, 2),
            "code_module": course_code if course_code in self.reference_stats.get("known_modules", []) else "BBB",
        }

        ordered_cols = self.numeric_features + self.categorical_features
        row_data = {col: feature_dict.get(col) for col in ordered_cols}
        df_row = pd.DataFrame([row_data])

        transparency = {
            "vle_engagement_estimated": vle_is_estimated,
            "vle_mapping_note": DEFAULT_VLE_MAPPING_NOTE if vle_is_estimated else "Direct VLE engagement metrics provided.",
            "course_module_mapped": row_data.get("code_module"),
            "submitted_course_label": course_code,
            "features_used": row_data,
        }
        return df_row, transparency

    def predict(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run real ML inference, calculate latency, and attach local SHAP attributions."""
        df_row, transparency = self.build_feature_row(payload)

        t0 = time.perf_counter()
        pred_class_idx = int(self.pipeline.predict(df_row)[0])
        proba_arr = self.pipeline.predict_proba(df_row)[0]
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probabilities = {
            CLASS_NAMES[i]: round(float(proba_arr[i]), 4) for i in range(len(proba_arr))
        }
        risk_category = CLASS_NAMES[pred_class_idx]
        confidence = round(float(proba_arr[pred_class_idx]), 4)

        # Continuous risk index (0–100) weighted by probability of Medium (0.55) and High (1.0)
        risk_score_0_100 = round(
            float(proba_arr[1] * 55.0 + proba_arr[2] * 100.0), 1
        )

        explanation = self.explainer.explain_instance(df_row, predicted_class_idx=pred_class_idx, top_k=8)

        return {
            "source": "ml_model_prediction",
            "source_label": "ML Model Prediction (Trained on OULAD Coursework & VLE Data)",
            "model_name": self.model_name,
            "model_version": self.model_version,
            "predicted_class_index": pred_class_idx,
            "predicted_risk_category": risk_category,
            "overall_risk_score": risk_score_0_100,
            "prediction_confidence": confidence,
            "class_probabilities": probabilities,
            "inference_latency_ms": latency_ms,
            "explainability": explanation,
            "feature_transparency": transparency,
        }
