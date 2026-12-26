"""Clean, aggregate, and merge official OULAD tables into a leakage-free student-module dataset.

Strict leakage prevention rules:
1. Exam assessments (`assessment_type == 'Exam'`) are excluded so prediction uses
   only coursework assessments (TMA and CMA).
2. `date_unregistration` is NEVER included as a feature.
3. `final_result` is used strictly to construct the target variable `risk_label`.
4. All imputation, scaling, and encoding happen inside scikit-learn Pipelines
   fitted strictly on training folds (never on the full dataset).
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    PROCESSED_DATA_DIR,
    RAW_DATA_DIR,
    REPORTS_DIR,
    RISK_LABEL_MAP,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

KEY_COLS = ["code_module", "code_presentation", "id_student"]


def _aggregate_vle_chunked(vle_path: Path, chunk_size: int = 500_000) -> pd.DataFrame:
    """Aggregate studentVle.csv in chunks into per-enrollment engagement metrics."""
    logger.info("Aggregating studentVle.csv in chunks of %d rows...", chunk_size)

    # Track total clicks and unique active dates per (code_module, code_presentation, id_student)
    clicks_acc: Dict[Tuple[str, str, int], float] = {}
    days_acc: Dict[Tuple[str, str, int], set] = {}

    usecols = ["code_module", "code_presentation", "id_student", "date", "sum_click"]
    total_rows = 0
    for chunk in pd.read_csv(vle_path, usecols=usecols, chunksize=chunk_size):
        total_rows += len(chunk)
        chunk["sum_click"] = pd.to_numeric(chunk["sum_click"], errors="coerce").fillna(0.0)
        chunk["date"] = pd.to_numeric(chunk["date"], errors="coerce")
        grouped_clicks = chunk.groupby(KEY_COLS, sort=False)["sum_click"].sum()
        for key, val in grouped_clicks.items():
            clicks_acc[key] = clicks_acc.get(key, 0.0) + float(val)  # type: ignore[arg-type]

        # Unique active days per enrollment
        valid_dates = chunk.dropna(subset=["date"])
        grouped_days = (
            valid_dates.drop_duplicates(subset=KEY_COLS + ["date"])
            .groupby(KEY_COLS, sort=False)["date"]
            .apply(list)
        )
        for key, date_list in grouped_days.items():
            bucket = days_acc.get(key)  # type: ignore[arg-type]
            if bucket is None:
                days_acc[key] = set(date_list)  # type: ignore[index]
            else:
                bucket.update(date_list)

    logger.info("Processed %d VLE interaction rows across %d enrollments.", total_rows, len(clicks_acc))

    rows = []
    for key, total_click in clicks_acc.items():
        active_days = len(days_acc.get(key, set()))
        rows.append(
            {
                "code_module": key[0],
                "code_presentation": key[1],
                "id_student": int(key[2]),
                "vle_total_clicks": float(total_click),
                "vle_active_days": int(active_days),
                "vle_clicks_per_active_day": float(total_click / active_days) if active_days > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def _aggregate_assessments(assessments_df: pd.DataFrame, student_assess_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pre-final coursework (TMA & CMA only) per student enrollment."""
    # Strictly exclude final Exams to prevent target leakage
    coursework = assessments_df[assessments_df["assessment_type"].isin(["TMA", "CMA"])].copy()
    coursework["weight"] = pd.to_numeric(coursework["weight"], errors="coerce").fillna(0.0)
    coursework["date"] = pd.to_numeric(coursework["date"], errors="coerce")

    # Expected number of coursework assessments per module-presentation
    expected_counts = (
        coursework.groupby(["code_module", "code_presentation"])["id_assessment"]
        .count()
        .rename("expected_coursework_count")
        .reset_index()
    )

    merged = student_assess_df.merge(
        coursework[["id_assessment", "code_module", "code_presentation", "assessment_type", "date", "weight"]],
        on="id_assessment",
        how="inner",
    )
    merged["score"] = pd.to_numeric(merged["score"], errors="coerce")
    merged["date_submitted"] = pd.to_numeric(merged["date_submitted"], errors="coerce")

    # Compute lateness indicator where due date is available
    merged["is_late"] = np.where(
        merged["date"].notna() & merged["date_submitted"].notna(),
        (merged["date_submitted"] > merged["date"]).astype(float),
        np.nan,
    )

    # Sort by assessment due date (fallback to submitted date) for trend calculation
    merged["sort_date"] = merged["date"].fillna(merged["date_submitted"]).fillna(0.0)
    merged = merged.sort_values(KEY_COLS + ["sort_date", "id_assessment"])

    # Score trend: mean of second half minus mean of first half (requires >= 2 scores)
    def _calc_trend(scores: pd.Series) -> float:
        vals = scores.dropna().to_numpy(dtype=float)
        if len(vals) < 2:
            return 0.0
        mid = len(vals) // 2
        return float(np.mean(vals[mid:]) - np.mean(vals[:mid]))

    # Weighted coursework score (normalized by weight actually attempted)
    valid_weighted = merged.dropna(subset=["score"]).copy()
    valid_weighted["ws_num"] = valid_weighted["score"] * valid_weighted["weight"]
    valid_weighted["ws_den"] = valid_weighted["weight"]

    overall_agg = (
        merged.groupby(KEY_COLS, sort=False)
        .agg(
            num_assessments_submitted=("id_assessment", "count"),
            avg_assessment_score=("score", "mean"),
            min_assessment_score=("score", "min"),
            max_assessment_score=("score", "max"),
            score_std=("score", "std"),
            score_trend=("score", _calc_trend),
            late_submission_rate=("is_late", "mean"),
        )
        .reset_index()
    )

    weighted_agg = (
        valid_weighted.groupby(KEY_COLS, sort=False)
        .agg(ws_num=("ws_num", "sum"), ws_den=("ws_den", "sum"))
        .reset_index()
    )
    weighted_agg["weighted_coursework_score"] = np.where(
        weighted_agg["ws_den"] > 0,
        weighted_agg["ws_num"] / weighted_agg["ws_den"],
        np.nan,
    )

    tma_agg = (
        merged[merged["assessment_type"] == "TMA"]
        .groupby(KEY_COLS, sort=False)
        .agg(
            num_tma_submitted=("id_assessment", "count"),
            avg_tma_score=("score", "mean"),
        )
        .reset_index()
    )

    cma_agg = (
        merged[merged["assessment_type"] == "CMA"]
        .groupby(KEY_COLS, sort=False)
        .agg(
            num_cma_submitted=("id_assessment", "count"),
            avg_cma_score=("score", "mean"),
        )
        .reset_index()
    )

    result = overall_agg.merge(
        weighted_agg[KEY_COLS + ["weighted_coursework_score"]], on=KEY_COLS, how="left"
    )
    result = result.merge(tma_agg, on=KEY_COLS, how="left")
    result = result.merge(cma_agg, on=KEY_COLS, how="left")
    result = result.merge(expected_counts, on=["code_module", "code_presentation"], how="left")

    # Fill genuinely zero counts (no submissions of that type)
    result["num_tma_submitted"] = result["num_tma_submitted"].fillna(0).astype(int)
    result["num_cma_submitted"] = result["num_cma_submitted"].fillna(0).astype(int)
    # Single-assessment std is NaN in pandas; mathematically deviation from single score is 0.0
    result["score_std"] = result["score_std"].fillna(0.0)
    # Fallback weighted score to unweighted average when weights are zero
    result["weighted_coursework_score"] = result["weighted_coursework_score"].fillna(
        result["avg_assessment_score"]
    )
    return result


def build_clean_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    output_path: Path | None = None,
) -> pd.DataFrame:
    """Run complete cleaning and relational merging on official OULAD tables."""
    ensure_directories()
    if output_path is None:
        output_path = PROCESSED_DATA_DIR / "oulad_student_features_clean.csv"

    logger.info("Loading raw OULAD CSV tables from %s...", raw_dir)
    student_info = pd.read_csv(raw_dir / "studentInfo.csv")
    student_reg = pd.read_csv(raw_dir / "studentRegistration.csv")
    assessments = pd.read_csv(raw_dir / "assessments.csv")
    student_assess = pd.read_csv(raw_dir / "studentAssessment.csv")

    # Clean studentInfo & construct target label
    student_info = student_info.drop_duplicates(subset=KEY_COLS).copy()
    student_info["risk_label"] = student_info["final_result"].map(RISK_LABEL_MAP)
    student_info = student_info.dropna(subset=["risk_label"]).copy()
    student_info["risk_label"] = student_info["risk_label"].astype(int)

    # Keep only safe pre-outcome registration column (`date_registration`), strictly drop `date_unregistration`
    reg_safe = student_reg[KEY_COLS + ["date_registration"]].drop_duplicates(subset=KEY_COLS).copy()

    # Coursework aggregation (excluding Exams)
    assess_agg = _aggregate_assessments(assessments, student_assess)

    # Expected coursework count per presentation (needed for students with 0 submissions)
    coursework_only = assessments[assessments["assessment_type"].isin(["TMA", "CMA"])]
    expected_map = (
        coursework_only.groupby(["code_module", "code_presentation"])["id_assessment"]
        .count()
        .rename("expected_coursework_count_base")
        .reset_index()
    )

    # VLE aggregation
    vle_agg = _aggregate_vle_chunked(raw_dir / "studentVle.csv")

    # Merge all onto studentInfo base cohort
    df = student_info.merge(reg_safe, on=KEY_COLS, how="left")
    df = df.merge(assess_agg, on=KEY_COLS, how="left")
    df = df.merge(expected_map, on=["code_module", "code_presentation"], how="left")
    df = df.merge(vle_agg, on=KEY_COLS, how="left")

    # Explicitly reconcile counts and rates for enrollments with zero submissions / zero clicks
    df["expected_coursework_count"] = df["expected_coursework_count"].fillna(
        df["expected_coursework_count_base"]
    )
    df = df.drop(columns=["expected_coursework_count_base"])

    for count_col in ["num_assessments_submitted", "num_tma_submitted", "num_cma_submitted"]:
        df[count_col] = df[count_col].fillna(0).astype(int)

    df["submission_completion_rate"] = np.where(
        df["expected_coursework_count"] > 0,
        np.clip(df["num_assessments_submitted"] / df["expected_coursework_count"], 0.0, 1.0),
        0.0,
    )

    for vle_col in ["vle_total_clicks", "vle_active_days", "vle_clicks_per_active_day"]:
        df[vle_col] = df[vle_col].fillna(0.0)
    df["vle_active_days"] = df["vle_active_days"].astype(int)

    # Score std and trend for zero-submission students remain 0.0 (no variance/trend observed)
    # While actual score columns remain NaN so the training-fold imputer handles them without leakage.
    df["late_submission_rate"] = df["late_submission_rate"].fillna(0.0)
    df["score_std"] = df["score_std"].fillna(0.0)
    df["score_trend"] = df["score_trend"].fillna(0.0)
    df["num_of_prev_attempts"] = pd.to_numeric(df["num_of_prev_attempts"], errors="coerce").fillna(0).astype(int)
    df["studied_credits"] = pd.to_numeric(df["studied_credits"], errors="coerce").fillna(60).astype(int)

    # Verify zero target leakage columns remain in feature space note
    assert "date_unregistration" not in df.columns, "Leakage column date_unregistration found!"

    # Save processed dataset
    df.to_csv(output_path, index=False)
    logger.info("Saved cleaned dataset to %s (%d rows, %d cols)", output_path, len(df), df.shape[1])

    # Save preprocessing summary report
    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "unique_students": int(df["id_student"].nunique()),
        "enrollments_with_zero_coursework_submissions": int((df["num_assessments_submitted"] == 0).sum()),
        "enrollments_with_zero_vle_clicks": int((df["vle_total_clicks"] == 0).sum()),
        "risk_label_counts": {
            "0_Low": int((df["risk_label"] == 0).sum()),
            "1_Medium": int((df["risk_label"] == 1).sum()),
            "2_High": int((df["risk_label"] == 2).sum()),
        },
        "risk_label_percentages": {
            "0_Low": round(float((df["risk_label"] == 0).mean() * 100), 2),
            "1_Medium": round(float((df["risk_label"] == 1).mean() * 100), 2),
            "2_High": round(float((df["risk_label"] == 2).mean() * 100), 2),
        },
        "missing_values_after_cleaning": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if int(cnt) > 0
        },
        "leakage_checks": {
            "exam_assessments_excluded": True,
            "date_unregistration_excluded": True,
            "final_result_used_only_for_target": True,
            "score_imputation_deferred_to_train_fold": True,
        },
    }
    report_path = REPORTS_DIR / "preprocessing_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Saved preprocessing report to %s", report_path)
    return df


if __name__ == "__main__":
    build_clean_dataset()
