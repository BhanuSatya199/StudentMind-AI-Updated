"""Evidence-based student problem diagnosis and personalized recommendation engine.

IMPORTANT DATASET HONESTY SEPARATION:
    This module does NOT pretend to be an ML prediction trained on OULAD.
    OULAD does not provide question-level correctness or topic-level mistake counts.
    All findings generated here are transparent, evidence-based diagnostic rules
    evaluated strictly on the topic-level and behavioral assessment responses
    submitted through the StudentMind AI interface.
"""

from __future__ import annotations

from typing import Any, Dict, List

from ml.config import DIAGNOSTIC_THRESHOLDS

SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3}


def _severity_max(a: str, b: str) -> str:
    return a if SEVERITY_RANK.get(a, 0) >= SEVERITY_RANK.get(b, 0) else b


def diagnose_student(
    payload: Dict[str, Any],
    ml_prediction: Dict[str, Any],
) -> Dict[str, Any]:
    """Identify topic weakness, repeated mistakes, inconsistent practice, and revision requirement."""
    t = DIAGNOSTIC_THRESHOLDS
    subject = str(payload.get("subject", "General Course")).strip()
    topics: List[Dict[str, Any]] = payload.get("topic_records", []) or []

    total_correct = int(payload.get("correct_answers", 0) or 0)
    total_incorrect = int(payload.get("incorrect_answers", 0) or 0)
    practice_freq = float(payload.get("practice_frequency", 0.0) or 0.0)
    avg_score = float(payload.get("avg_assessment_score", 0.0) or 0.0)
    prev_score = payload.get("previous_assessment_performance")
    attempts = int(payload.get("number_of_attempts", 1) or 1)
    assignment_scores = [float(x) for x in payload.get("assignment_scores", []) if x is not None]
    quiz_scores = [float(x) for x in payload.get("quiz_scores", []) if x is not None]

    findings: List[Dict[str, Any]] = []
    weak_topics: List[Dict[str, Any]] = []
    topic_summaries: List[Dict[str, Any]] = []
    recommendations: List[Dict[str, Any]] = []

    # ── 1. Topic Weakness & 2. Repeated Mistakes (Topic-Level Evidence) ─────────
    for rec in topics:
        topic_name = str(rec.get("topic_name", "Unnamed Topic")).strip()
        q_attempted = int(rec.get("questions_attempted", 0) or 0)
        q_correct = int(rec.get("correct_answers", 0) or 0)
        q_incorrect = int(rec.get("incorrect_answers", 0) or 0)

        # Normalize effective total attempted safely
        denom = max(q_attempted, q_correct + q_incorrect)
        if denom <= 0:
            continue
        accuracy = q_correct / denom
        error_rate = q_incorrect / denom

        status = "Strong"
        if accuracy < t["topic_high_error_accuracy"]:
            status = "Weak (High)"
        elif accuracy < t["topic_medium_error_accuracy"]:
            status = "Needs Attention (Medium)"

        topic_summaries.append(
            {
                "topic_name": topic_name,
                "questions_attempted": denom,
                "correct_answers": q_correct,
                "incorrect_answers": q_incorrect,
                "accuracy_pct": round(accuracy * 100, 1),
                "error_rate_pct": round(error_rate * 100, 1),
                "status": status,
            }
        )

        # Problem Category 1: Topic Weakness
        if denom >= t["topic_min_questions"] and accuracy < t["topic_medium_error_accuracy"]:
            sev = "High" if accuracy < t["topic_high_error_accuracy"] else "Medium"
            weak_topics.append(
                {
                    "topic_name": topic_name,
                    "accuracy_pct": round(accuracy * 100, 1),
                    "questions_attempted": denom,
                    "incorrect_answers": q_incorrect,
                    "severity": sev,
                }
            )
            findings.append(
                {
                    "category": "Topic Weakness",
                    "topic": topic_name,
                    "severity": sev,
                    "source": "diagnostic_rule_engine",
                    "evidence": (
                        f"{q_correct}/{denom} correct ({accuracy * 100:.1f}% accuracy, "
                        f"{q_incorrect} incorrect) in '{topic_name}'."
                    ),
                    "explanation": (
                        f"Accuracy on '{topic_name}' falls below the "
                        f"{'50%' if sev == 'High' else '70%'} mastery threshold, indicating "
                        f"{'severe' if sev == 'High' else 'moderate'} conceptual gaps."
                    ),
                    "recommended_action": (
                        f"Rebuild core fundamentals for '{topic_name}' in {subject}: review lecture notes, "
                        f"work through 3–5 solved examples, then complete a targeted 10-question mastery drill."
                    ),
                }
            )
            recommendations.append(
                {
                    "priority": sev,
                    "category": "Topic Weakness",
                    "topic": topic_name,
                    "title": f"Target conceptual remediation in {topic_name}",
                    "action": (
                        f"Spend 45–60 min reviewing core concepts of '{topic_name}' followed by untimed "
                        f"practice until accuracy reaches at least 80% (currently {accuracy * 100:.1f}%)."
                    ),
                    "linked_evidence": f"{q_correct}/{denom} correct in '{topic_name}'",
                }
            )

        # Problem Category 2: Repeated Mistakes (topic-level)
        if (
            q_incorrect >= t["repeated_mistakes_high_count"]
            and error_rate >= t["repeated_error_rate_high"]
        ) or (
            q_incorrect >= t["repeated_mistakes_medium_count"]
            and error_rate >= t["repeated_error_rate_medium"]
        ):
            sev = (
                "High"
                if (q_incorrect >= t["repeated_mistakes_high_count"] and error_rate >= t["repeated_error_rate_high"])
                else "Medium"
            )
            findings.append(
                {
                    "category": "Repeated Mistakes",
                    "topic": topic_name,
                    "severity": sev,
                    "source": "diagnostic_rule_engine",
                    "evidence": (
                        f"{q_incorrect} incorrect answers out of {denom} attempts "
                        f"({error_rate * 100:.1f}% error rate) in '{topic_name}'."
                    ),
                    "explanation": (
                        f"Repeated errors in '{topic_name}' suggest a recurring misconception or "
                        f"procedural mistake rather than an isolated slip."
                    ),
                    "recommended_action": (
                        f"Maintain an error log for '{topic_name}': categorize each of the {q_incorrect} "
                        f"wrong answers (concept gap vs. misread vs. calculation), correct them step-by-step, "
                        f"and re-attempt similar items after 24 hours."
                    ),
                }
            )
            recommendations.append(
                {
                    "priority": sev,
                    "category": "Repeated Mistakes",
                    "topic": topic_name,
                    "title": f"Break recurring error pattern in {topic_name}",
                    "action": (
                        f"Review each of the {q_incorrect} incorrect responses in '{topic_name}' and write "
                        f"a 1-sentence rule explaining the right method before retrying."
                    ),
                    "linked_evidence": f"{q_incorrect} errors ({error_rate * 100:.1f}% error rate)",
                }
            )

    # Check overall repeated mistakes if no topic-level repeated mistake fired
    has_topic_repeated = any(f["category"] == "Repeated Mistakes" for f in findings)
    total_q = total_correct + total_incorrect
    if not has_topic_repeated and total_q > 0:
        overall_err_rate = total_incorrect / total_q
        if (
            total_incorrect >= t["repeated_mistakes_high_count"]
            and overall_err_rate >= t["repeated_error_rate_high"]
        ) or (
            total_incorrect >= t["repeated_mistakes_medium_count"]
            and overall_err_rate >= t["repeated_error_rate_medium"]
        ):
            sev = "High" if overall_err_rate >= t["repeated_error_rate_high"] else "Medium"
            findings.append(
                {
                    "category": "Repeated Mistakes",
                    "topic": f"Overall ({subject})",
                    "severity": sev,
                    "source": "diagnostic_rule_engine",
                    "evidence": (
                        f"{total_incorrect} total incorrect answers across {total_q} questions "
                        f"({overall_err_rate * 100:.1f}% overall error rate) over {attempts} attempt(s)."
                    ),
                    "explanation": (
                        "Elevated overall error rate indicates recurring mistakes across assessments. "
                        "Adding granular topic breakdowns will pinpoint exact sub-topics."
                    ),
                    "recommended_action": (
                        "Audit past wrong answers to separate conceptual gaps from careless mistakes, "
                        "then complete spaced re-testing on missed problem types."
                    ),
                }
            )
            recommendations.append(
                {
                    "priority": sev,
                    "category": "Repeated Mistakes",
                    "topic": f"Overall ({subject})",
                    "title": "Conduct a structured error-review session",
                    "action": (
                        f"Re-solve missed questions ({total_incorrect} incorrect) without peeking at solutions "
                        f"and track which question types fail repeatedly."
                    ),
                    "linked_evidence": f"{total_incorrect}/{total_q} incorrect overall",
                }
            )

    # ── 3. Inconsistent Practice ────────────────────────────────────────────────
    if practice_freq < t["practice_medium_sessions_per_week"]:
        sev = "High" if practice_freq < t["practice_low_sessions_per_week"] else "Medium"
        findings.append(
            {
                "category": "Inconsistent Practice",
                "topic": f"Study Habits ({subject})",
                "severity": sev,
                "source": "diagnostic_rule_engine",
                "evidence": (
                    f"Reported practice frequency is {practice_freq:.1f} session(s)/week "
                    f"(recommended baseline: >= 4.0 sessions/week)."
                ),
                "explanation": (
                    "Infrequent study sessions weaken long-term memory consolidation and increase "
                    "reliance on last-minute cramming before assessments."
                ),
                "recommended_action": (
                    "Schedule 4–5 shorter focused study blocks (30–40 min each) spread across the week "
                    "with active recall quizzes instead of infrequent long sessions."
                ),
            }
        )
        recommendations.append(
            {
                "priority": sev,
                "category": "Inconsistent Practice",
                "topic": "Study Routine",
                "title": "Establish a regular weekly practice cadence",
                "action": (
                    f"Increase practice from {practice_freq:.1f} to at least 4 structured sessions per week, "
                    f"alternating between concept review and timed mini-quizzes."
                ),
                "linked_evidence": f"{practice_freq:.1f} sessions/week",
            }
        )

    # Also inspect high score volatility across assignments/quizzes as inconsistency signal
    combined_scores = assignment_scores + quiz_scores
    if len(combined_scores) >= 2:
        spread = max(combined_scores) - min(combined_scores)
        if spread >= 25.0 and not any(f["category"] == "Inconsistent Practice" for f in findings):
            findings.append(
                {
                    "category": "Inconsistent Practice",
                    "topic": f"Assessment Consistency ({subject})",
                    "severity": "Medium",
                    "source": "diagnostic_rule_engine",
                    "evidence": (
                        f"Score range spans {spread:.1f} points "
                        f"(min {min(combined_scores):.1f} to max {max(combined_scores):.1f})."
                    ),
                    "explanation": (
                        "Large swings between assessments indicate uneven preparation across units."
                    ),
                    "recommended_action": (
                        "Apply a consistent pre-assessment checklist 48 hours before every quiz or assignment."
                    ),
                }
            )
            recommendations.append(
                {
                    "priority": "Medium",
                    "category": "Inconsistent Practice",
                    "topic": "Preparation Consistency",
                    "title": "Stabilize performance across assessments",
                    "action": (
                        f"Your scores vary by {spread:.1f} pts; allocate uniform weekly prep time to "
                        f"both quizzes and assignments."
                    ),
                    "linked_evidence": f"Score spread {min(combined_scores):.1f}–{max(combined_scores):.1f}",
                }
            )

    # ── 4. Revision Requirement ─────────────────────────────────────────────────
    score_drop = None
    if prev_score is not None:
        score_drop = float(prev_score) - avg_score

    if score_drop is not None and score_drop >= t["revision_score_drop_medium"]:
        sev = "High" if score_drop >= t["revision_score_drop_high"] else "Medium"
        findings.append(
            {
                "category": "Revision Requirement",
                "topic": f"Performance Retention ({subject})",
                "severity": sev,
                "source": "diagnostic_rule_engine",
                "evidence": (
                    f"Average assessment score ({avg_score:.1f}) dropped by {score_drop:.1f} points "
                    f"compared to previous performance ({float(prev_score):.1f})."
                ),
                "explanation": (
                    "A notable decline from prior performance signals knowledge decay or increasing "
                    "difficulty with newer topics requiring immediate spaced revision."
                ),
                "recommended_action": (
                    "Execute a 1–3–7 day spaced revision cycle covering both foundational topics and "
                    "recent units before taking the next graded assessment."
                ),
            }
        )
        recommendations.append(
            {
                "priority": sev,
                "category": "Revision Requirement",
                "topic": f"Cumulative Revision ({subject})",
                "title": "Launch immediate spaced-revision plan",
                "action": (
                    f"Reverse the {score_drop:.1f}-pt drop by revisiting earlier summaries on Day 1, "
                    f"practicing mixed questions on Day 3, and taking a self-test on Day 7."
                ),
                "linked_evidence": f"Drop from {float(prev_score):.1f} to {avg_score:.1f}",
            }
        )
    elif avg_score < t["revision_borderline_score"] or weak_topics:
        sev = "High" if avg_score < 50.0 else "Medium"
        topic_list_str = ", ".join(w["topic_name"] for w in weak_topics[:3]) or subject
        evidence_parts = []
        if avg_score < t["revision_borderline_score"]:
            evidence_parts.append(
                f"Average assessment score ({avg_score:.1f}) is below the {t['revision_borderline_score']:.0f} mastery benchmark."
            )
        if weak_topics:
            evidence_parts.append(
                f"{len(weak_topics)} weak topic(s) detected ({topic_list_str})."
            )
        findings.append(
            {
                "category": "Revision Requirement",
                "topic": topic_list_str,
                "severity": sev,
                "source": "diagnostic_rule_engine",
                "evidence": " ".join(evidence_parts),
                "explanation": (
                    "Cumulative revision is required to reinforce borderline/weak concepts and "
                    "prevent forgetting before upcoming evaluations."
                ),
                "recommended_action": (
                    f"Create concise summary sheets for {topic_list_str} and schedule two 30-minute "
                    f"spaced retrieval reviews over the next 7 days."
                ),
            }
        )
        recommendations.append(
            {
                "priority": sev,
                "category": "Revision Requirement",
                "topic": topic_list_str,
                "title": "Complete spaced revision for consolidation",
                "action": (
                    f"Revisit {topic_list_str} with flashcards/active recall twice this week and verify "
                    f"retention using a short mixed-topic quiz."
                ),
                "linked_evidence": " ".join(evidence_parts),
            }
        )

    # Sort findings & recommendations by severity (High -> Medium -> Low)
    findings.sort(key=lambda f: SEVERITY_RANK.get(f["severity"], 0), reverse=True)
    recommendations.sort(key=lambda r: SEVERITY_RANK.get(r["priority"], 0), reverse=True)
    weak_topics.sort(key=lambda w: w["accuracy_pct"])

    # Compute overall combined diagnostic summary (preserving separation from ML label!)
    ml_risk = ml_prediction["predicted_risk_category"]
    diag_severity = "Low"
    for f in findings:
        diag_severity = _severity_max(diag_severity, f["severity"])

    if not recommendations:
        recommendations.append(
            {
                "priority": "Low",
                "category": "Maintenance",
                "topic": subject,
                "title": "Maintain current learning momentum",
                "action": (
                    "No significant learning difficulties were triggered by current evidence. "
                    "Continue weekly practice and periodic self-testing to sustain mastery."
                ),
                "linked_evidence": f"Avg score {avg_score:.1f}, practice {practice_freq:.1f} sessions/wk",
            }
        )

    categories_identified = list(dict.fromkeys(f["category"] for f in findings))

    if findings:
        explanation_summary = (
            f"The OULAD-trained {ml_prediction['model_name']} model predicts **{ml_risk} Learning Risk** "
            f"(confidence {ml_prediction['prediction_confidence'] * 100:.1f}%). Separately, analysis of "
            f"the submitted assessment and topic evidence flagged {len(findings)} diagnostic finding(s) "
            f"across: {', '.join(categories_identified)}."
        )
    else:
        explanation_summary = (
            f"The OULAD-trained {ml_prediction['model_name']} model predicts **{ml_risk} Learning Risk** "
            f"(confidence {ml_prediction['prediction_confidence'] * 100:.1f}%). No topic-level weakness, "
            f"repeated mistake pattern, practice inconsistency, or urgent revision requirement was detected "
            f"from the submitted responses."
        )

    return {
        "source": "evidence_based_diagnosis_engine",
        "source_label": "Evidence-Based Diagnostic Engine (Submitted Topic & Practice Responses — Separate from OULAD ML Model)",
        "diagnostic_severity": diag_severity,
        "problem_categories": categories_identified,
        "weak_topics": weak_topics,
        "topic_summaries": topic_summaries,
        "findings": findings,
        "recommendations": recommendations,
        "explanation_summary": explanation_summary,
        "separation_notice": (
            "Course-level learning risk is predicted by the ML model trained on OULAD coursework and VLE logs. "
            "Separately, topic weakness, repeated mistakes, inconsistent practice, and revision requirement are computed "
            "transparently from the submitted student responses, since OULAD does not provide question-level data."
        ),
    }
