"""Leakage-free feature selection analysis performed strictly on the training split."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif
from sklearn.impute import SimpleImputer

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    CATEGORICAL_FEATURES,
    CORRELATION_THRESHOLD,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REPORTS_DIR,
    VARIANCE_THRESHOLD,
    ensure_directories,
)

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def select_features_on_train(
    train_df: pd.DataFrame,
    candidate_numeric: List[str] | None = None,
    candidate_categorical: List[str] | None = None,
    corr_threshold: float = CORRELATION_THRESHOLD,
    var_threshold: float = VARIANCE_THRESHOLD,
) -> Tuple[List[str], List[str], Dict[str, object]]:
    """Run variance filtering, mutual information ranking, and correlation pruning on train_df only."""
    ensure_directories()
    numeric_cols = list(candidate_numeric or NUMERIC_FEATURES)
    cat_cols = list(candidate_categorical or CATEGORICAL_FEATURES)

    X_num_raw = train_df[numeric_cols].copy()
    y_train = train_df["risk_label"].astype(int).to_numpy()

    imputer = SimpleImputer(strategy="median")
    X_num_imp = pd.DataFrame(imputer.fit_transform(X_num_raw), columns=numeric_cols)

    # 1. Variance threshold check
    vt = VarianceThreshold(threshold=var_threshold)
    vt.fit(X_num_imp)
    low_var_dropped = [col for col, keep in zip(numeric_cols, vt.get_support()) if not keep]
    after_var = [col for col in numeric_cols if col not in low_var_dropped]

    # 2. Mutual information ranking (computed strictly on train split)
    mi_scores_arr = mutual_info_classif(X_num_imp[after_var], y_train, random_state=RANDOM_STATE)
    mi_scores = {
        col: round(float(score), 5)
        for col, score in sorted(zip(after_var, mi_scores_arr), key=lambda x: x[1], reverse=True)
    }

    # 3. Correlation pruning: when |r| >= threshold, drop the feature with lower MI score
    corr_matrix = X_num_imp[after_var].corr().abs()
    corr_dropped: List[Dict[str, object]] = []
    dropped_set = set()

    cols_by_mi = sorted(after_var, key=lambda c: mi_scores[c], reverse=True)
    for i, col_a in enumerate(cols_by_mi):
        if col_a in dropped_set:
            continue
        for col_b in cols_by_mi[i + 1 :]:
            if col_b in dropped_set:
                continue
            r_val = float(corr_matrix.loc[col_a, col_b])
            if np.isfinite(r_val) and r_val >= corr_threshold:
                dropped_set.add(col_b)
                corr_dropped.append(
                    {
                        "dropped": col_b,
                        "kept": col_a,
                        "abs_correlation": round(r_val, 4),
                        "dropped_mi": mi_scores[col_b],
                        "kept_mi": mi_scores[col_a],
                    }
                )

    selected_numeric = [col for col in after_var if col not in dropped_set]

    report: Dict[str, object] = {
        "method": "VarianceThreshold + Mutual Information + Pairwise Pearson Correlation Pruning",
        "fit_scope": "training_split_only (zero test leakage)",
        "correlation_threshold": corr_threshold,
        "variance_threshold": var_threshold,
        "candidate_numeric_count": len(numeric_cols),
        "low_variance_dropped": low_var_dropped,
        "high_correlation_dropped": corr_dropped,
        "selected_numeric_features": selected_numeric,
        "selected_categorical_features": cat_cols,
        "mutual_information_scores": mi_scores,
    }

    report_path = REPORTS_DIR / "feature_selection_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(
        "Feature selection complete: kept %d/%d numeric features (dropped %d low-var, %d high-corr).",
        len(selected_numeric),
        len(numeric_cols),
        len(low_var_dropped),
        len(corr_dropped),
    )
    return selected_numeric, cat_cols, report
