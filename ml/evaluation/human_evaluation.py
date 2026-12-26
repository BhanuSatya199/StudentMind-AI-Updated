"""Persistent Human Evaluation & Learning Gain Assessment module (SQLite-backed).

Research Integrity Rules:
1. Every record carries an explicit `is_synthetic` flag (0 = real participant, 1 = synthetic test).
2. Real-study aggregates NEVER include synthetic test records.
3. Study status remains "PENDING" until genuine (non-synthetic) participants complete
   Pre-test -> Intervention -> Post-test.
4. Informed consent is mandatory before storing any pre-test record.
5. Participant IDs must be anonymized (emails/URLs rejected).
"""

from __future__ import annotations

import csv
import io
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats

from ml.config import PROJECT_ROOT
from ml.evaluation.question_bank import QUESTION_BANK, grade_assessment

STUDY_DIR = PROJECT_ROOT / "data" / "study"
DEFAULT_DB_PATH = STUDY_DIR / "human_evaluation.db"

EMAIL_RE = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _validate_anonymized_id(participant_id: str) -> str:
    cleaned = participant_id.strip()
    if not cleaned:
        raise ValueError("participant_id cannot be blank.")
    if EMAIL_RE.search(cleaned):
        raise ValueError(
            "participant_id must be anonymized (do not use email addresses or personal identifiers)."
        )
    if len(cleaned) > 40:
        raise ValueError("participant_id must be 40 characters or fewer.")
    return cleaned


def _cohens_dz_label(dz: float) -> str:
    a = abs(dz)
    if a < 0.2:
        return "negligible"
    if a < 0.5:
        return "small"
    if a < 0.8:
        return "medium"
    return "large"


def _compute_cohort_stats(records: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
    """Compute descriptive statistics, learning gains, significance tests, and effect size."""
    n_total = len(records)
    completed = [r for r in records if r["status"] == "completed" and r["post_test_score"] is not None]
    n_completed = len(completed)
    n_incomplete = n_total - n_completed

    pre_all = [float(r["pre_test_score"]) for r in records if r["pre_test_score"] is not None]
    pre_comp = [float(r["pre_test_score"]) for r in completed]
    post_comp = [float(r["post_test_score"]) for r in completed]
    gains = [p2 - p1 for p1, p2 in zip(pre_comp, post_comp)]
    hake_gains = [
        (p2 - p1) / (100.0 - p1)
        for p1, p2 in zip(pre_comp, post_comp)
        if p1 < 100.0
    ]

    def _dist(vals: List[float]) -> Dict[str, Any]:
        if not vals:
            return {"n": 0, "mean": None, "median": None, "std": None, "min": None, "max": None, "values": []}
        arr = np.asarray(vals, dtype=float)
        return {
            "n": int(len(arr)),
            "mean": round(float(np.mean(arr)), 2),
            "median": round(float(np.median(arr)), 2),
            "std": round(float(np.std(arr, ddof=1)), 2) if len(arr) >= 2 else 0.0,
            "min": round(float(np.min(arr)), 2),
            "max": round(float(np.max(arr)), 2),
            "values": [round(float(v), 2) for v in arr],
        }

    pre_dist_all = _dist(pre_all)
    pre_dist_comp = _dist(pre_comp)
    post_dist_comp = _dist(post_comp)
    gain_dist = _dist(gains)

    pct_improvement: Optional[float] = None
    if pre_dist_comp["mean"] is not None and pre_dist_comp["mean"] > 0 and gain_dist["mean"] is not None:
        pct_improvement = round((gain_dist["mean"] / pre_dist_comp["mean"]) * 100.0, 2)

    mean_hake: Optional[float] = round(float(np.mean(hake_gains)), 4) if hake_gains else None

    # Statistical significance & effect size (strictly only when mathematically valid)
    stat_tests: Dict[str, Any] = {
        "eligible": False,
        "reason": "Requires at least 2 completed paired pre/post evaluations with non-zero variance.",
        "paired_t_test": None,
        "wilcoxon_signed_rank": None,
        "cohens_dz": None,
        "effect_size_interpretation": None,
    }
    if n_completed >= 2:
        diff_arr = np.asarray(gains, dtype=float)
        diff_std = float(np.std(diff_arr, ddof=1))
        if diff_std > 0:
            t_res = stats.ttest_rel(post_comp, pre_comp)
            dz = float(np.mean(diff_arr) / diff_std)
            wilc_out: Optional[Dict[str, Any]] = None
            try:
                non_zero = diff_arr[diff_arr != 0]
                if len(non_zero) >= 1:
                    w_res = stats.wilcoxon(non_zero)
                    wilc_out = {
                        "statistic": round(float(w_res.statistic), 4),
                        "p_value": round(float(w_res.pvalue), 6),
                        "significant_at_0_05": bool(float(w_res.pvalue) < 0.05),
                    }
            except Exception as exc:
                wilc_out = {"error": str(exc)}

            stat_tests = {
                "eligible": True,
                "reason": None,
                "paired_t_test": {
                    "t_statistic": round(float(t_res.statistic), 4),
                    "df": int(n_completed - 1),
                    "p_value": round(float(t_res.pvalue), 6),
                    "significant_at_0_05": bool(float(t_res.pvalue) < 0.05),
                },
                "wilcoxon_signed_rank": wilc_out,
                "cohens_dz": round(dz, 4),
                "effect_size_interpretation": _cohens_dz_label(dz),
            }
        else:
            stat_tests["reason"] = "Zero variance in paired score differences (all gains identical)."

    individual = [
        {
            "id": r["id"],
            "participant_id": r["participant_id"],
            "topic": r["topic"],
            "pre_test_score": r["pre_test_score"],
            "post_test_score": r["post_test_score"],
            "learning_gain": r["learning_gain"],
            "normalized_gain_hake": r["normalized_gain_hake"],
            "intervention_completed": r["intervention_completed"],
            "intervention_duration_minutes": r["intervention_duration_minutes"],
            "status": r["status"],
        }
        for r in records
    ]

    return {
        "cohort_label": label,
        "participants_total": n_total,
        "completed_evaluations": n_completed,
        "incomplete_evaluations": n_incomplete,
        "pre_test_distribution_all": pre_dist_all,
        "pre_test_distribution_completed": pre_dist_comp,
        "post_test_distribution_completed": post_dist_comp,
        "learning_gain_distribution": gain_dist,
        "mean_normalized_gain_hake": mean_hake,
        "overall_percentage_improvement": pct_improvement,
        "statistical_tests": stat_tests,
        "individual_results": individual,
    }


class HumanEvaluationStore:
    """SQLite-backed store for anonymized pre-test -> intervention -> post-test studies."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS study_evaluations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    participant_id TEXT NOT NULL,
                    consent_given INTEGER NOT NULL CHECK (consent_given = 1),
                    is_synthetic INTEGER NOT NULL DEFAULT 0,
                    subject TEXT NOT NULL,
                    topic_id TEXT,
                    topic TEXT NOT NULL,
                    assessment_source TEXT NOT NULL,
                    pre_test_score REAL NOT NULL,
                    pre_test_answers_json TEXT,
                    pre_test_at TEXT NOT NULL,
                    recommendations_provided_json TEXT,
                    intervention_completed INTEGER NOT NULL DEFAULT 0,
                    intervention_duration_minutes INTEGER DEFAULT 0,
                    intervention_notes TEXT,
                    intervention_updated_at TEXT,
                    post_test_score REAL,
                    post_test_answers_json TEXT,
                    post_test_at TEXT,
                    learning_gain REAL,
                    normalized_gain_hake REAL,
                    status TEXT NOT NULL DEFAULT 'pre_test_done',
                    UNIQUE(participant_id, topic, is_synthetic)
                )
                """
            )
            conn.commit()

    def _row_to_dict(self, row: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(row["id"]),
            "participant_id": row["participant_id"],
            "consent_given": bool(row["consent_given"]),
            "is_synthetic": bool(row["is_synthetic"]),
            "subject": row["subject"],
            "topic_id": row["topic_id"],
            "topic": row["topic"],
            "assessment_source": row["assessment_source"],
            "pre_test_score": float(row["pre_test_score"]),
            "pre_test_answers": json.loads(row["pre_test_answers_json"]) if row["pre_test_answers_json"] else None,
            "pre_test_at": row["pre_test_at"],
            "recommendations_provided": json.loads(row["recommendations_provided_json"])
            if row["recommendations_provided_json"]
            else [],
            "intervention_completed": bool(row["intervention_completed"]),
            "intervention_duration_minutes": int(row["intervention_duration_minutes"] or 0),
            "intervention_notes": row["intervention_notes"] or "",
            "intervention_updated_at": row["intervention_updated_at"],
            "post_test_score": None if row["post_test_score"] is None else float(row["post_test_score"]),
            "post_test_answers": json.loads(row["post_test_answers_json"]) if row["post_test_answers_json"] else None,
            "post_test_at": row["post_test_at"],
            "learning_gain": None if row["learning_gain"] is None else float(row["learning_gain"]),
            "normalized_gain_hake": None
            if row["normalized_gain_hake"] is None
            else float(row["normalized_gain_hake"]),
            "status": row["status"],
        }

    def record_pre_test(
        self,
        participant_id: str,
        consent_given: bool,
        subject: str,
        topic: str,
        topic_id: Optional[str] = None,
        answers: Optional[Dict[str, int]] = None,
        manual_score: Optional[float] = None,
        is_synthetic: bool = False,
        recommendations_provided: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        if not consent_given:
            raise ValueError("Informed consent is required before recording evaluation data.")
        pid = _validate_anonymized_id(participant_id)
        topic_clean = topic.strip()
        subject_clean = subject.strip()
        if not topic_clean or not subject_clean:
            raise ValueError("subject and topic are required.")

        graded = None
        if topic_id and answers:
            graded = grade_assessment(topic_id, "pre_test", answers)
            score = graded["score"]
            source = "verified_question_bank"
            if topic_id in QUESTION_BANK:
                topic_clean = QUESTION_BANK[topic_id]["topic"]
                subject_clean = QUESTION_BANK[topic_id]["subject"]
        elif manual_score is not None:
            if manual_score < 0 or manual_score > 100:
                raise ValueError("manual_score must be between 0 and 100.")
            score = round(float(manual_score), 2)
            source = "manual_entry"
        else:
            raise ValueError("Provide either verified question bank answers or a manual_score (0–100).")

        recs_json = json.dumps(recommendations_provided or [])
        now = _now_iso()

        with self._connect() as conn:
            try:
                cur = conn.execute(
                    """
                    INSERT INTO study_evaluations (
                        participant_id, consent_given, is_synthetic, subject, topic_id, topic,
                        assessment_source, pre_test_score, pre_test_answers_json, pre_test_at,
                        recommendations_provided_json, status
                    ) VALUES (?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'pre_test_done')
                    """,
                    (
                        pid,
                        1 if is_synthetic else 0,
                        subject_clean,
                        topic_id,
                        topic_clean,
                        source,
                        score,
                        json.dumps(graded["item_results"]) if graded else None,
                        now,
                        recs_json,
                    ),
                )
                conn.commit()
                row_id = cur.lastrowid
            except sqlite3.IntegrityError as exc:
                raise ValueError(
                    f"Participant '{pid}' already has an evaluation record for topic '{topic_clean}' "
                    f"in the {'synthetic' if is_synthetic else 'real'} cohort."
                ) from exc
            row = conn.execute("SELECT * FROM study_evaluations WHERE id = ?", (row_id,)).fetchone()
        return self._row_to_dict(row)

    def record_intervention(
        self,
        evaluation_id: int,
        recommendations_provided: List[str],
        intervention_completed: bool,
        intervention_duration_minutes: int = 0,
        intervention_notes: str = "",
    ) -> Dict[str, Any]:
        if intervention_duration_minutes < 0 or intervention_duration_minutes > 10000:
            raise ValueError("intervention_duration_minutes must be between 0 and 10000.")
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM study_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
            if not existing:
                raise KeyError(f"Evaluation record {evaluation_id} not found.")
            new_status = existing["status"]
            if new_status != "completed":
                new_status = "intervention_done" if intervention_completed else "intervention_in_progress"
            conn.execute(
                """
                UPDATE study_evaluations
                SET recommendations_provided_json = ?,
                    intervention_completed = ?,
                    intervention_duration_minutes = ?,
                    intervention_notes = ?,
                    intervention_updated_at = ?,
                    status = ?
                WHERE id = ?
                """,
                (
                    json.dumps([r.strip() for r in recommendations_provided if r.strip()]),
                    1 if intervention_completed else 0,
                    int(intervention_duration_minutes),
                    intervention_notes.strip(),
                    now,
                    new_status,
                    evaluation_id,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM study_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
        return self._row_to_dict(row)

    def record_post_test(
        self,
        evaluation_id: int,
        answers: Optional[Dict[str, int]] = None,
        manual_score: Optional[float] = None,
    ) -> Dict[str, Any]:
        now = _now_iso()
        with self._connect() as conn:
            existing = conn.execute("SELECT * FROM study_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
            if not existing:
                raise KeyError(f"Evaluation record {evaluation_id} not found.")

            topic_id = existing["topic_id"]
            graded = None
            if topic_id and answers:
                graded = grade_assessment(topic_id, "post_test", answers)
                post_score = graded["score"]
            elif manual_score is not None:
                if manual_score < 0 or manual_score > 100:
                    raise ValueError("manual_score must be between 0 and 100.")
                post_score = round(float(manual_score), 2)
            else:
                raise ValueError("Provide either verified question bank answers or a manual_score (0–100).")

            pre_score = float(existing["pre_test_score"])
            learning_gain = round(post_score - pre_score, 2)
            hake_g = round((post_score - pre_score) / (100.0 - pre_score), 4) if pre_score < 100.0 else None

            conn.execute(
                """
                UPDATE study_evaluations
                SET post_test_score = ?,
                    post_test_answers_json = ?,
                    post_test_at = ?,
                    learning_gain = ?,
                    normalized_gain_hake = ?,
                    status = 'completed'
                WHERE id = ?
                """,
                (
                    post_score,
                    json.dumps(graded["item_results"]) if graded else None,
                    now,
                    learning_gain,
                    hake_g,
                    evaluation_id,
                ),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM study_evaluations WHERE id = ?", (evaluation_id,)).fetchone()
        return self._row_to_dict(row)

    def list_records(self, cohort: str = "all") -> List[Dict[str, Any]]:
        query = "SELECT * FROM study_evaluations"
        params: tuple = ()
        if cohort == "real":
            query += " WHERE is_synthetic = 0"
        elif cohort == "synthetic":
            query += " WHERE is_synthetic = 1"
        query += " ORDER BY id DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def clear_synthetic_records(self) -> int:
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM study_evaluations WHERE is_synthetic = 1")
            conn.commit()
            return int(cur.rowcount)

    def get_analytics(self) -> Dict[str, Any]:
        real_records = self.list_records(cohort="real")
        synth_records = self.list_records(cohort="synthetic")

        real_stats = _compute_cohort_stats(real_records, "Real Classroom / Lab Study Participants")
        synth_stats = _compute_cohort_stats(synth_records, "Synthetic Software Verification Entries (NOT Research Data)")

        study_status = "PENDING" if real_stats["completed_evaluations"] == 0 else "ACTIVE_DATA_COLLECTED"

        return {
            "study_status": study_status,
            "integrity_notice": (
                "Real-study metrics and synthetic software-testing entries are strictly separated. "
                "Study status remains PENDING until genuine consented participants complete "
                "Pre-test -> Personalized Intervention -> Post-test."
            ),
            "privacy_safeguards": [
                "Mandatory informed consent check before storing any pre-test data.",
                "Anonymized participant IDs only (email addresses rejected by API validation).",
                "No names, roll numbers, or personally identifiable information stored.",
            ],
            "study_limitations": [
                "Single-group pre/post design cannot isolate maturation or testing effects without a control group.",
                "Small sample sizes reduce statistical power of paired t-test and Wilcoxon tests.",
                "External validity depends on recruiting students across diverse courses and cohorts.",
            ],
            "real_study": real_stats,
            "synthetic_demo": synth_stats,
        }

    def export_report_csv(self, cohort: str = "real") -> str:
        records = self.list_records(cohort=cohort)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(
            [
                "id",
                "participant_id",
                "is_synthetic",
                "consent_given",
                "subject",
                "topic",
                "assessment_source",
                "pre_test_score",
                "intervention_completed",
                "intervention_duration_minutes",
                "post_test_score",
                "learning_gain",
                "normalized_gain_hake",
                "status",
                "pre_test_at",
                "post_test_at",
            ]
        )
        for r in records:
            writer.writerow(
                [
                    r["id"],
                    r["participant_id"],
                    r["is_synthetic"],
                    r["consent_given"],
                    r["subject"],
                    r["topic"],
                    r["assessment_source"],
                    r["pre_test_score"],
                    r["intervention_completed"],
                    r["intervention_duration_minutes"],
                    r["post_test_score"],
                    r["learning_gain"],
                    r["normalized_gain_hake"],
                    r["status"],
                    r["pre_test_at"],
                    r["post_test_at"],
                ]
            )
        return output.getvalue()
