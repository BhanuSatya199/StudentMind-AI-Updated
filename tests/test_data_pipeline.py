"""Tests for OULAD dataset integrity, preprocessing, leakage checks, and splits."""

from __future__ import annotations

import json

import pandas as pd

from ml.config import (
    NUMERIC_FEATURES,
    PROCESSED_DATA_DIR,
    REQUIRED_OULAD_FILES,
    RAW_DATA_DIR,
)
from ml.data_collection.download_oulad import verify_raw_files


def test_raw_oulad_files_present() -> None:
    status = verify_raw_files(RAW_DATA_DIR)
    assert status["all_present"] is True, f"Missing raw files: {status['missing']}"
    for fname in REQUIRED_OULAD_FILES:
        assert status["files"][fname]["size_bytes"] > 0


def test_processed_dataset_no_leakage_columns() -> None:
    clean_path = PROCESSED_DATA_DIR / "oulad_student_features_clean.csv"
    assert clean_path.exists(), "Cleaned dataset missing."
    df = pd.read_csv(clean_path)

    assert len(df) > 25_000
    assert "risk_label" in df.columns
    assert set(df["risk_label"].unique()).issubset({0, 1, 2})
    assert "date_unregistration" not in df.columns, "Leakage column date_unregistration must be removed!"
    for feat in NUMERIC_FEATURES:
        assert feat in df.columns, f"Missing engineered feature: {feat}"


def test_student_grouped_split_has_zero_overlap() -> None:
    manifest_path = PROCESSED_DATA_DIR / "split_manifest.json"
    assert manifest_path.exists(), "Split manifest missing."
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    assert manifest["student_overlap_count"] == 0
    assert manifest["train_rows"] > 0
    assert manifest["test_rows"] > 0

    train_ids = set(pd.read_csv(PROCESSED_DATA_DIR / "train_split.csv", usecols=["id_student"])["id_student"])
    test_ids = set(pd.read_csv(PROCESSED_DATA_DIR / "test_split.csv", usecols=["id_student"])["id_student"])
    assert len(train_ids.intersection(test_ids)) == 0
