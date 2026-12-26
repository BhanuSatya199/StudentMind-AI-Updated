"""Inspect the downloaded official OULAD CSV tables and emit a JSON summary report."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    RAW_DATA_DIR,
    REPORTS_DIR,
    REQUIRED_OULAD_FILES,
    RISK_LABEL_MAP,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def inspect_oulad(raw_dir: Path = RAW_DATA_DIR) -> Dict[str, object]:
    """Generate comprehensive inspection statistics across all OULAD tables."""
    ensure_directories()
    summary: Dict[str, object] = {
        "dataset": "Open University Learning Analytics Dataset (OULAD)",
        "raw_dir": str(raw_dir),
        "tables": {},
    }

    for filename in REQUIRED_OULAD_FILES:
        path = raw_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Required OULAD file missing: {path}")

        if filename == "studentVle.csv":
            # Read in chunks to keep memory footprint low (~10.6M rows)
            row_count = 0
            null_counts: Dict[str, int] = {}
            columns = []
            unique_students = set()
            total_clicks = 0
            for chunk in pd.read_csv(path, chunksize=500_000):
                if not columns:
                    columns = list(chunk.columns)
                    null_counts = {col: 0 for col in columns}
                row_count += len(chunk)
                for col in columns:
                    null_counts[col] += int(chunk[col].isna().sum())
                unique_students.update(chunk["id_student"].unique().tolist())
                total_clicks += int(chunk["sum_click"].fillna(0).sum())

            summary["tables"][filename] = {  # type: ignore[index]
                "rows": row_count,
                "columns": columns,
                "num_columns": len(columns),
                "missing_values": null_counts,
                "unique_students_in_vle": len(unique_students),
                "total_vle_clicks": total_clicks,
                "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
            }
            logger.info("Inspected %s: %d rows (chunked)", filename, row_count)
            continue

        df = pd.read_csv(path)
        table_info: Dict[str, object] = {
            "rows": int(len(df)),
            "columns": list(df.columns),
            "num_columns": int(df.shape[1]),
            "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
            "missing_values": {col: int(cnt) for col, cnt in df.isna().sum().items()},
            "duplicate_rows": int(df.duplicated().sum()),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
        }

        if filename == "studentInfo.csv":
            table_info["unique_students"] = int(df["id_student"].nunique())
            table_info["unique_modules"] = sorted(df["code_module"].unique().tolist())
            table_info["final_result_distribution"] = {
                str(k): int(v) for k, v in df["final_result"].value_counts().items()
            }
            mapped = df["final_result"].map(RISK_LABEL_MAP)
            table_info["mapped_risk_distribution"] = {
                "Low (Distinction/Pass)": int((mapped == 0).sum()),
                "Medium (Fail)": int((mapped == 1).sum()),
                "High (Withdrawn)": int((mapped == 2).sum()),
            }
            # Students enrolled in multiple modules (proves GroupSplit by id_student is required)
            enrollments_per_student = df.groupby("id_student").size()
            table_info["students_with_multiple_enrollments"] = int((enrollments_per_student > 1).sum())

        if filename == "assessments.csv":
            table_info["assessment_type_counts"] = {
                str(k): int(v) for k, v in df["assessment_type"].value_counts().items()
            }
            table_info["coursework_assessments_excluding_exam"] = int(
                (df["assessment_type"] != "Exam").sum()
            )

        summary["tables"][filename] = table_info  # type: ignore[index]
        logger.info("Inspected %s: %d rows, %d cols", filename, len(df), df.shape[1])

    report_path = REPORTS_DIR / "dataset_inspection.json"
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Saved inspection report to %s", report_path)
    return summary


if __name__ == "__main__":
    inspect_oulad()
