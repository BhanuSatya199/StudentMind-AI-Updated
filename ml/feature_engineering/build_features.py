"""Build leakage-free modeling table, student-grouped split, and empirical mapping stats."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TEST_SIZE,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def load_clean_dataset(path: Path | None = None) -> pd.DataFrame:
    if path is None:
        path = PROCESSED_DATA_DIR / "oulad_student_features_clean.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at {path}. Run ml/preprocessing/preprocess.py first."
        )
    return pd.read_csv(path)


def create_student_grouped_split(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, object]]:
    """Split enrollments by `id_student` so no student appears in both train and test sets."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(splitter.split(df, df["risk_label"], groups=df["id_student"]))

    train_df = df.iloc[train_idx].copy().reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)

    # Hard verification: zero student overlap
    train_students = set(train_df["id_student"].unique())
    test_students = set(test_df["id_student"].unique())
    overlap = train_students.intersection(test_students)
    assert len(overlap) == 0, f"Data leakage detected! {len(overlap)} students in both splits."

    manifest = {
        "split_strategy": "GroupShuffleSplit(group='id_student')",
        "test_size_requested": test_size,
        "random_state": random_state,
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "train_unique_students": int(len(train_students)),
        "test_unique_students": int(len(test_students)),
        "student_overlap_count": int(len(overlap)),
        "train_class_distribution": {
            str(int(k)): int(v) for k, v in train_df["risk_label"].value_counts().sort_index().items()
        },
        "test_class_distribution": {
            str(int(k)): int(v) for k, v in test_df["risk_label"].value_counts().sort_index().items()
        },
    }
    return train_df, test_df, manifest


def compute_training_reference_stats(train_df: pd.DataFrame) -> Dict[str, object]:
    """Compute empirical quantiles strictly on training data for interactive form mapping."""
    vle_days = train_df["vle_active_days"].to_numpy(dtype=float)
    vle_clicks_per_day = train_df.loc[train_df["vle_active_days"] > 0, "vle_clicks_per_active_day"].to_numpy(
        dtype=float
    )
    expected_cw = train_df.groupby("code_module")["expected_coursework_count"].median().to_dict()

    stats = {
        "vle_active_days_p10": round(float(np.percentile(vle_days, 10)), 2),
        "vle_active_days_p25": round(float(np.percentile(vle_days, 25)), 2),
        "vle_active_days_p50": round(float(np.percentile(vle_days, 50)), 2),
        "vle_active_days_p75": round(float(np.percentile(vle_days, 75)), 2),
        "vle_active_days_p90": round(float(np.percentile(vle_days, 90)), 2),
        "vle_active_days_p95": round(float(np.percentile(vle_days, 95)), 2),
        "vle_clicks_per_active_day_median": round(float(np.median(vle_clicks_per_day)), 2)
        if len(vle_clicks_per_day) > 0
        else 15.0,
        "expected_coursework_by_module": {str(k): float(v) for k, v in expected_cw.items()},
        "global_expected_coursework_median": float(train_df["expected_coursework_count"].median()),
        "known_modules": sorted(train_df["code_module"].dropna().unique().tolist()),
        "feature_medians": {
            col: round(float(train_df[col].median()), 4)
            for col in NUMERIC_FEATURES
            if col in train_df.columns
        },
        "numeric_features_summary": {
            col: {
                "mean": round(float(train_df[col].mean()), 3),
                "std": round(float(train_df[col].std()), 3),
                "min": round(float(train_df[col].min()), 3),
                "median": round(float(train_df[col].median()), 3),
                "max": round(float(train_df[col].max()), 3),
            }
            for col in NUMERIC_FEATURES
            if col in train_df.columns
        },
    }
    return stats


def prepare_feature_matrices(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    numeric_cols: List[str] | None = None,
    categorical_cols: List[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.Series]:
    """Extract X_train, y_train, groups_train, X_test, y_test cleanly."""
    num = numeric_cols if numeric_cols is not None else list(NUMERIC_FEATURES)
    cat = categorical_cols if categorical_cols is not None else list(CATEGORICAL_FEATURES)
    feature_cols = num + cat

    X_train = train_df[feature_cols].copy()
    y_train = train_df["risk_label"].astype(int).copy()
    groups_train = train_df["id_student"].copy()

    X_test = test_df[feature_cols].copy()
    y_test = test_df["risk_label"].astype(int).copy()
    return X_train, y_train, groups_train, X_test, y_test


def run_feature_build() -> Dict[str, object]:
    """Build and persist the split manifest and reference statistics."""
    ensure_directories()
    df = load_clean_dataset()
    train_df, test_df, manifest = create_student_grouped_split(df)
    ref_stats = compute_training_reference_stats(train_df)

    train_path = PROCESSED_DATA_DIR / "train_split.csv"
    test_path = PROCESSED_DATA_DIR / "test_split.csv"
    train_df.to_csv(train_path, index=False)
    test_df.to_csv(test_path, index=False)

    manifest_path = PROCESSED_DATA_DIR / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    stats_path = REPORTS_DIR / "training_reference_stats.json"
    stats_path.write_text(json.dumps(ref_stats, indent=2), encoding="utf-8")

    logger.info(
        "Split saved: train=%d (%d students), test=%d (%d students), overlap=0",
        manifest["train_rows"],
        manifest["train_unique_students"],
        manifest["test_rows"],
        manifest["test_unique_students"],
    )
    return {"manifest": manifest, "reference_stats": ref_stats}


if __name__ == "__main__":
    run_feature_build()
