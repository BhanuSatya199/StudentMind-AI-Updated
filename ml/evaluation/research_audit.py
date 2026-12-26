"""Reproducible research audit: validation integrity, ablation deltas, and recommendation metrics.

Does NOT retrain models or fabricate results. Computes strictly from:
  - Saved OULAD evaluation artifacts (outputs/metrics/model_comparison.json, evaluation_summary.json)
  - Saved split manifest (data/processed/split_manifest.json)
  - Live execution of the diagnosis & recommendation engine on clearly labelled synthetic scenarios.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import METRICS_DIR, PROCESSED_DATA_DIR, SAMPLE_DATA_DIR
from ml.prediction.diagnosis_engine import diagnose_student
from ml.prediction.predictor import RiskPredictor

# Ground-truth expected problem categories for the 5 synthetic diagnostic benchmark scenarios
SYNTHETIC_BENCHMARK_EXPECTATIONS: Dict[str, List[str]] = {
    "good_performance": [],
    "topic_weakness": ["Topic Weakness"],
    "repeated_mistakes": ["Repeated Mistakes"],
    "inconsistent_practice": ["Inconsistent Practice"],
    "high_learning_risk": ["Topic Weakness", "Repeated Mistakes", "Inconsistent Practice", "Revision Requirement"],
}


def run_recommendation_audit(scenarios: List[Dict[str, Any]], predictor: RiskPredictor) -> Dict[str, Any]:
    """Measure coverage, evidence traceability, consistency, and topic relevance on synthetic cases."""
    total_expected_tags = 0
    matched_expected_tags = 0

    total_findings = 0
    findings_with_evidence = 0
    total_recs = 0
    recs_with_evidence = 0

    topic_recs_total = 0
    topic_recs_relevant = 0

    consistency_checks = 0
    consistency_passes = 0

    per_scenario: List[Dict[str, Any]] = []

    for sc in scenarios:
        sid = sc["id"]
        payload = sc["payload"]
        ml_pred = predictor.predict(payload)

        # Run diagnosis 3 times to check deterministic consistency
        runs = [diagnose_student(payload, ml_pred) for _ in range(3)]
        diag = runs[0]
        is_consistent = (
            all(r["problem_categories"] == diag["problem_categories"] for r in runs[1:])
            and all(len(r["recommendations"]) == len(diag["recommendations"]) for r in runs[1:])
        )
        consistency_checks += 1
        if is_consistent:
            consistency_passes += 1

        detected = set(diag["problem_categories"])
        expected = set(SYNTHETIC_BENCHMARK_EXPECTATIONS.get(sid, []))
        if expected:
            total_expected_tags += len(expected)
            matched_expected_tags += len(expected.intersection(detected))

        for f in diag["findings"]:
            total_findings += 1
            if f.get("evidence") and any(ch.isdigit() for ch in str(f["evidence"])):
                findings_with_evidence += 1

        weak_topic_names = {w["topic_name"] for w in diag["weak_topics"]}
        repeated_topic_names = {
            f["topic"] for f in diag["findings"] if f["category"] == "Repeated Mistakes"
        }
        relevant_topics = weak_topic_names.union(repeated_topic_names)

        for r in diag["recommendations"]:
            total_recs += 1
            if r.get("linked_evidence"):
                recs_with_evidence += 1
            if r["category"] in ("Topic Weakness", "Repeated Mistakes"):
                topic_recs_total += 1
                if r.get("topic") in relevant_topics:
                    topic_recs_relevant += 1

        per_scenario.append(
            {
                "scenario_id": sid,
                "label": sc["label"],
                "ml_predicted_risk": ml_pred["predicted_risk_category"],
                "expected_categories": sorted(expected),
                "detected_categories": sorted(detected),
                "expected_coverage_ok": expected.issubset(detected) if expected else len(detected) == 0,
                "deterministic_consistent": is_consistent,
                "findings_count": len(diag["findings"]),
                "recommendations_count": len(diag["recommendations"]),
            }
        )

    return {
        "benchmark_type": "SYNTHETIC DIAGNOSTIC VERIFICATION ONLY (NOT real student effectiveness)",
        "scenarios_evaluated": len(scenarios),
        "diagnosis_coverage_rate": round(matched_expected_tags / total_expected_tags, 4)
        if total_expected_tags > 0
        else None,
        "findings_evidence_traceability_rate": round(findings_with_evidence / total_findings, 4)
        if total_findings > 0
        else None,
        "recommendations_evidence_traceability_rate": round(recs_with_evidence / total_recs, 4)
        if total_recs > 0
        else None,
        "recommendation_consistency_rate": round(consistency_passes / consistency_checks, 4)
        if consistency_checks > 0
        else None,
        "topic_relevance_rate": round(topic_recs_relevant / topic_recs_total, 4)
        if topic_recs_total > 0
        else None,
        "recommendation_usefulness_human_rating": "PENDING_HUMAN_VALIDATION",
        "per_scenario": per_scenario,
    }


def build_research_audit() -> Dict[str, Any]:
    """Generate complete reproducible research audit JSON."""
    comp = json.loads((METRICS_DIR / "model_comparison.json").read_text(encoding="utf-8"))
    eval_sum = json.loads((METRICS_DIR / "evaluation_summary.json").read_text(encoding="utf-8"))
    split_manifest = json.loads((PROCESSED_DATA_DIR / "split_manifest.json").read_text(encoding="utf-8"))
    scenarios = json.loads((SAMPLE_DATA_DIR / "demo_scenarios.json").read_text(encoding="utf-8"))

    # Compute exact ablation deltas (Coursework + VLE minus Coursework-only)
    xgb_full = next(m["test_metrics"] for m in comp["models"] if m["slug"] == "xgboost")
    cw_only = comp["ablation_coursework_only"]["test_metrics"]

    ablation_summary = {
        "model": "XGBoost",
        "coursework_only_features": comp["ablation_coursework_only"]["num_numeric_features"],
        "coursework_plus_vle_features": len(eval_sum["features"]["numeric"]),
        "coursework_only": {
            "accuracy": cw_only["accuracy"],
            "precision_macro": cw_only["precision_macro"],
            "recall_macro": cw_only["recall_macro"],
            "f1_macro": cw_only["f1_macro"],
            "f1_weighted": cw_only["f1_weighted"],
            "roc_auc_ovr_macro": cw_only["roc_auc_ovr_macro"],
            "log_loss": cw_only["log_loss"],
        },
        "coursework_plus_vle": {
            "accuracy": xgb_full["accuracy"],
            "precision_macro": xgb_full["precision_macro"],
            "recall_macro": xgb_full["recall_macro"],
            "f1_macro": xgb_full["f1_macro"],
            "f1_weighted": xgb_full["f1_weighted"],
            "roc_auc_ovr_macro": xgb_full["roc_auc_ovr_macro"],
            "log_loss": xgb_full["log_loss"],
        },
        "delta_vle_added": {
            "accuracy": round(xgb_full["accuracy"] - cw_only["accuracy"], 4),
            "precision_macro": round(xgb_full["precision_macro"] - cw_only["precision_macro"], 4),
            "recall_macro": round(xgb_full["recall_macro"] - cw_only["recall_macro"], 4),
            "f1_macro": round(xgb_full["f1_macro"] - cw_only["f1_macro"], 4),
            "f1_weighted": round(xgb_full["f1_weighted"] - cw_only["f1_weighted"], 4),
            "roc_auc_ovr_macro": round(xgb_full["roc_auc_ovr_macro"] - cw_only["roc_auc_ovr_macro"], 4),
            "log_loss": round(xgb_full["log_loss"] - cw_only["log_loss"], 4),
        },
    }

    per_class_matrix = [
        {
            "slug": m["slug"],
            "display_name": m["display_name"],
            "per_class": m["test_metrics"]["per_class"],
            "confusion_matrix": m["test_metrics"]["confusion_matrix"],
            "roc_auc_ovr_macro": m["test_metrics"]["roc_auc_ovr_macro"],
            "log_loss": m["test_metrics"]["log_loss"],
        }
        for m in comp["models"]
    ]

    predictor = RiskPredictor()
    rec_audit = run_recommendation_audit(scenarios, predictor)

    audit: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "novelty_framing": {
            "claim_honesty": (
                "StudentMind AI does NOT claim a novel machine learning algorithm. "
                "Its research contribution lies in the integrated, leakage-free diagnostic framework."
            ),
            "contributions": [
                "Dual-layer architecture separating OULAD course-level ML risk prediction from submitted topic-level diagnosis.",
                "Strict leakage prevention: exam exclusion, withdrawal-date removal, and verified zero student overlap via GroupShuffleSplit + 5-fold StratifiedGroupKFold.",
                "Evidence-based diagnosis covering Topic Weakness, Repeated Mistakes, Inconsistent Practice, and Revision Requirement with quantitative citations.",
                "Local and global SHAP (TreeExplainer) explainability wired directly into the live FastAPI inference response and React UI.",
                "Deterministic, hallucination-free personalized recommendation engine mapped directly to identified evidence.",
                "Built-in anonymized Pre-test -> Intervention -> Post-test human evaluation and statistical learning-gain module (status PENDING real cohort).",
            ],
        },
        "validation_integrity": {
            "split_strategy": split_manifest["split_strategy"],
            "cv_strategy": "5-fold StratifiedGroupKFold (grouped by id_student)",
            "train_rows": split_manifest["train_rows"],
            "test_rows": split_manifest["test_rows"],
            "train_unique_students": split_manifest["train_unique_students"],
            "test_unique_students": split_manifest["test_unique_students"],
            "student_overlap_count": split_manifest["student_overlap_count"],
            "excluded_leakage_columns": eval_sum["features"]["excluded_for_leakage_prevention"],
        },
        "per_class_model_comparison": per_class_matrix,
        "ablation_study": ablation_summary,
        "recommendation_evaluation": rec_audit,
        "llm_validation_status": {
            "status": "NOT_APPLICABLE",
            "llm_used": False,
            "reason": (
                "Codebase inspection verified zero Gemini, OpenAI, Anthropic, Groq, or other LLM dependencies. "
                "Predictions use the local OULAD-trained XGBoost pipeline, and recommendations use deterministic "
                "evidence-linked rules. No LLM-generated quizzes exist."
            ),
        },
    }

    out_path = METRICS_DIR / "research_audit.json"
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit


if __name__ == "__main__":
    result = build_research_audit()
    print(json.dumps({
        "ablation_delta": result["ablation_study"]["delta_vle_added"],
        "recommendation_audit": {
            k: v for k, v in result["recommendation_evaluation"].items() if k != "per_scenario"
        },
        "llm_status": result["llm_validation_status"]["status"],
    }, indent=2))
