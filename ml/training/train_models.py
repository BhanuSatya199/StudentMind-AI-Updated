"""Train, cross-validate, compare, select, evaluate, and persist all 4 ML models.

Models evaluated:
    1. Logistic Regression
    2. Decision Tree
    3. Random Forest
    4. XGBoost

Validation & leakage prevention:
    - Outer holdout split uses GroupShuffleSplit grouped by `id_student` (zero overlap).
    - Feature selection runs strictly on the training split.
    - Inner 5-fold CV uses StratifiedGroupKFold grouped by `id_student`.
    - Preprocessing (imputation, scaling, encoding) lives inside sklearn Pipelines.
    - Best model selection uses CV Macro F1-score (never test-set peeking).
"""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from ml.config import (
    CLASS_LABELS,
    CV_FOLDS,
    DEFAULT_VLE_MAPPING_NOTE,
    METRICS_DIR,
    MODEL_VERSION,
    OULAD_DOI,
    OULAD_LANDING_URL,
    PROCESSED_DATA_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    ensure_directories,
)
from ml.evaluation.evaluate import compute_classification_metrics, summarize_cv_scores
from ml.evaluation.plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_eda_score_and_vle,
    plot_feature_importance,
    plot_model_comparison,
    plot_shap_summary,
)
from ml.explainability.explainer import ModelExplainer, compute_model_feature_importance
from ml.feature_engineering.build_features import (
    compute_training_reference_stats,
    create_student_grouped_split,
    load_clean_dataset,
    prepare_feature_matrices,
)
from ml.feature_engineering.feature_selection import select_features_on_train
from ml.training.model_registry import save_best_model, save_candidate_model

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")


def _build_preprocessor(numeric_cols: List[str], cat_cols: List[str], scale_numeric: bool) -> ColumnTransformer:
    num_steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), numeric_cols),
            ("cat", cat_pipe, cat_cols),
        ],
        remainder="drop",
    )


def _build_candidate_pipelines(numeric_cols: List[str], cat_cols: List[str]) -> List[Dict[str, Any]]:
    """Define the 4 candidate ML model pipelines with justified imbalance handling."""
    return [
        {
            "slug": "logistic_regression",
            "display_name": "Logistic Regression",
            "uses_sample_weight": False,
            "imbalance_strategy": "class_weight='balanced'",
            "pipeline": Pipeline(
                [
                    ("preprocessor", _build_preprocessor(numeric_cols, cat_cols, scale_numeric=True)),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=1200,
                            class_weight="balanced",
                            C=1.0,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "slug": "decision_tree",
            "display_name": "Decision Tree",
            "uses_sample_weight": False,
            "imbalance_strategy": "class_weight='balanced'",
            "pipeline": Pipeline(
                [
                    ("preprocessor", _build_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                    (
                        "classifier",
                        DecisionTreeClassifier(
                            max_depth=10,
                            min_samples_leaf=20,
                            class_weight="balanced",
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),
        },
        {
            "slug": "random_forest",
            "display_name": "Random Forest",
            "uses_sample_weight": False,
            "imbalance_strategy": "class_weight='balanced_subsample'",
            "pipeline": Pipeline(
                [
                    ("preprocessor", _build_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            n_estimators=260,
                            max_depth=16,
                            min_samples_leaf=4,
                            class_weight="balanced_subsample",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
        {
            "slug": "xgboost",
            "display_name": "XGBoost",
            "uses_sample_weight": True,
            "imbalance_strategy": "balanced_sample_weights",
            "pipeline": Pipeline(
                [
                    ("preprocessor", _build_preprocessor(numeric_cols, cat_cols, scale_numeric=False)),
                    (
                        "classifier",
                        XGBClassifier(
                            n_estimators=260,
                            max_depth=6,
                            learning_rate=0.07,
                            subsample=0.85,
                            colsample_bytree=0.85,
                            min_child_weight=3,
                            eval_metric="mlogloss",
                            tree_method="hist",
                            random_state=RANDOM_STATE,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
        },
    ]


def _run_ablation_coursework_only(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    selected_numeric: List[str],
    cat_cols: List[str],
) -> Dict[str, Any]:
    """Compare coursework-only features vs coursework+VLE engagement using XGBoost."""
    cw_numeric = [c for c in selected_numeric if not c.startswith("vle_")]
    X_tr, y_tr, _, X_te, y_te = prepare_feature_matrices(train_df, test_df, cw_numeric, cat_cols)

    pipe = Pipeline(
        [
            ("preprocessor", _build_preprocessor(cw_numeric, cat_cols, scale_numeric=False)),
            (
                "classifier",
                XGBClassifier(
                    n_estimators=220,
                    max_depth=6,
                    learning_rate=0.07,
                    subsample=0.85,
                    colsample_bytree=0.85,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    sw = compute_sample_weight("balanced", y_tr)
    pipe.fit(X_tr, y_tr, classifier__sample_weight=sw)
    preds = pipe.predict(X_te)
    proba = pipe.predict_proba(X_te)
    metrics = compute_classification_metrics(y_te.to_numpy(), preds, proba)
    return {
        "experiment": "Coursework-only ablation (excluding VLE clickstream features)",
        "model": "XGBoost",
        "num_numeric_features": len(cw_numeric),
        "features_used": cw_numeric + cat_cols,
        "test_metrics": metrics,
    }


def train_and_evaluate() -> Dict[str, Any]:
    """Run full training, CV comparison, model selection, SHAP, plots, and persistence."""
    ensure_directories()
    start_total = time.perf_counter()

    # 1. Load cleaned dataset & create student-grouped split
    df = load_clean_dataset()
    train_df, test_df, split_manifest = create_student_grouped_split(df)
    ref_stats = compute_training_reference_stats(train_df)

    # Save splits & manifests
    train_df.to_csv(PROCESSED_DATA_DIR / "train_split.csv", index=False)
    test_df.to_csv(PROCESSED_DATA_DIR / "test_split.csv", index=False)
    (PROCESSED_DATA_DIR / "split_manifest.json").write_text(
        json.dumps(split_manifest, indent=2), encoding="utf-8"
    )
    (REPORTS_DIR / "training_reference_stats.json").write_text(
        json.dumps(ref_stats, indent=2), encoding="utf-8"
    )

    # 2. Generate EDA figures on full dataset
    plot_class_distribution(df)
    plot_eda_score_and_vle(df)

    # 3. Leakage-free feature selection strictly on training split
    selected_numeric, selected_cat, fs_report = select_features_on_train(train_df)
    X_train, y_train, groups_train, X_test, y_test = prepare_feature_matrices(
        train_df, test_df, selected_numeric, selected_cat
    )

    logger.info(
        "Training 4 models on %d rows (%d selected numeric + %d categorical features), testing on %d rows...",
        len(X_train),
        len(selected_numeric),
        len(selected_cat),
        len(X_test),
    )

    cv_splitter = StratifiedGroupKFold(n_splits=CV_FOLDS)
    scoring = {
        "accuracy": "accuracy",
        "precision_macro": "precision_macro",
        "recall_macro": "recall_macro",
        "f1_macro": "f1_macro",
        "f1_weighted": "f1_weighted",
    }

    candidates = _build_candidate_pipelines(selected_numeric, selected_cat)
    model_results: List[Dict[str, Any]] = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for spec in candidates:
        slug = spec["slug"]
        display_name = spec["display_name"]
        pipeline: Pipeline = spec["pipeline"]
        logger.info("Evaluating %s (%d-fold StratifiedGroupKFold)...", display_name, CV_FOLDS)

        t0 = time.perf_counter()
        if spec["uses_sample_weight"]:
            # Compute balanced sample weights per CV fold safely
            fold_scores: Dict[str, List[float]] = {f"test_{k}": [] for k in scoring}
            for tr_idx, va_idx in cv_splitter.split(X_train, y_train, groups=groups_train):
                X_tr_f, y_tr_f = X_train.iloc[tr_idx], y_train.iloc[tr_idx]
                X_va_f, y_va_f = X_train.iloc[va_idx], y_train.iloc[va_idx]
                sw_f = compute_sample_weight("balanced", y_tr_f)
                from sklearn.base import clone

                fold_pipe = clone(pipeline)
                fold_pipe.fit(X_tr_f, y_tr_f, classifier__sample_weight=sw_f)
                va_pred = fold_pipe.predict(X_va_f)
                m = compute_classification_metrics(y_va_f.to_numpy(), va_pred)
                fold_scores["test_accuracy"].append(m["accuracy"])
                fold_scores["test_precision_macro"].append(m["precision_macro"])
                fold_scores["test_recall_macro"].append(m["recall_macro"])
                fold_scores["test_f1_macro"].append(m["f1_macro"])
                fold_scores["test_f1_weighted"].append(m["f1_weighted"])
            cv_raw = {k: np.asarray(v) for k, v in fold_scores.items()}
            sw_full = compute_sample_weight("balanced", y_train)
            pipeline.fit(X_train, y_train, classifier__sample_weight=sw_full)
        else:
            cv_raw = cross_validate(
                pipeline,
                X_train,
                y_train,
                groups=groups_train,
                cv=cv_splitter,
                scoring=scoring,
                n_jobs=1,
            )
            pipeline.fit(X_train, y_train)

        train_seconds = round(time.perf_counter() - t0, 2)
        cv_summary = summarize_cv_scores(cv_raw)

        # Evaluate on untouched holdout test set
        y_pred = pipeline.predict(X_test)
        y_proba = pipeline.predict_proba(X_test) if hasattr(pipeline, "predict_proba") else None
        test_metrics = compute_classification_metrics(y_test.to_numpy(), y_pred, y_proba)

        save_candidate_model(slug, pipeline)
        fitted_pipelines[slug] = pipeline

        result_entry = {
            "slug": slug,
            "display_name": display_name,
            "imbalance_strategy": spec["imbalance_strategy"],
            "training_and_cv_seconds": train_seconds,
            "cv_summary": cv_summary,
            "test_metrics": test_metrics,
        }
        model_results.append(result_entry)
        logger.info(
            "  %s -> CV Macro F1: %.4f (+/- %.4f) | Test Acc: %.4f | Test Macro F1: %.4f | Test Weighted F1: %.4f",
            display_name,
            cv_summary["f1_macro"]["mean"],
            cv_summary["f1_macro"]["std"],
            test_metrics["accuracy"],
            test_metrics["f1_macro"],
            test_metrics["f1_weighted"],
        )

    # 4. Select best model strictly by 5-fold CV Macro F1-score
    best_entry = max(model_results, key=lambda r: r["cv_summary"]["f1_macro"]["mean"])
    best_slug = best_entry["slug"]
    best_name = best_entry["display_name"]
    best_pipeline = fitted_pipelines[best_slug]
    logger.info(
        "Selected best model (by CV Macro F1): %s (CV Macro F1 = %.4f, Test Macro F1 = %.4f)",
        best_name,
        best_entry["cv_summary"]["f1_macro"]["mean"],
        best_entry["test_metrics"]["f1_macro"],
    )

    # 5. Native feature importance + SHAP explainability
    native_importances = compute_model_feature_importance(best_pipeline)
    explainer = ModelExplainer(best_pipeline, background_X=X_train)
    shap_global = explainer.global_importance(X_test, max_samples=500)

    # 6. Coursework-only ablation study
    logger.info("Running coursework-only ablation study (without VLE features)...")
    ablation = _run_ablation_coursework_only(train_df, test_df, selected_numeric, selected_cat)

    # 7. Generate visual evaluation charts
    plot_model_comparison(model_results)
    plot_confusion_matrix(best_entry["test_metrics"]["confusion_matrix"], best_name)
    if native_importances:
        plot_feature_importance(
            [(item["feature"], item["importance"]) for item in native_importances],
            best_name,
        )
    if shap_global:
        plot_shap_summary(shap_global, best_name)

    # 8. Build & save model metadata + metrics reports
    trained_at = datetime.now(timezone.utc).isoformat()
    total_seconds = round(time.perf_counter() - start_total, 2)

    metadata: Dict[str, Any] = {
        "project": "StudentMind AI",
        "model_version": MODEL_VERSION,
        "trained_at_utc": trained_at,
        "selection_criterion": "Highest 5-fold StratifiedGroupKFold CV Macro F1-score (grouped by id_student)",
        "selected_model_slug": best_slug,
        "selected_model_name": best_name,
        "imbalance_strategy": best_entry["imbalance_strategy"],
        "class_labels": list(CLASS_LABELS),
        "target_mapping": {
            "Low": "OULAD final_result in ['Distinction', 'Pass']",
            "Medium": "OULAD final_result == 'Fail'",
            "High": "OULAD final_result == 'Withdrawn'",
        },
        "dataset": {
            "name": "Open University Learning Analytics Dataset (OULAD)",
            "doi": OULAD_DOI,
            "landing_url": OULAD_LANDING_URL,
            "total_enrollments": int(len(df)),
            "unique_students": int(df["id_student"].nunique()),
            "train_enrollments": split_manifest["train_rows"],
            "test_enrollments": split_manifest["test_rows"],
            "student_overlap": split_manifest["student_overlap_count"],
        },
        "features": {
            "numeric": selected_numeric,
            "categorical": selected_cat,
            "all": selected_numeric + selected_cat,
            "excluded_for_leakage_prevention": [
                "final_result",
                "date_unregistration",
                "Exam assessments",
            ],
            "vle_mapping_note": DEFAULT_VLE_MAPPING_NOTE,
        },
        "reference_stats": ref_stats,
        "best_model_cv_summary": best_entry["cv_summary"],
        "best_model_test_metrics": best_entry["test_metrics"],
        "feature_importance": native_importances[:20],
        "shap_available": explainer.explainer is not None,
        "shap_explainer_type": explainer.explainer_type,
        "shap_global_importance": shap_global[:20],
        "models_compared": [
            {
                "slug": m["slug"],
                "display_name": m["display_name"],
                "selected": m["slug"] == best_slug,
                "imbalance_strategy": m["imbalance_strategy"],
                "training_and_cv_seconds": m["training_and_cv_seconds"],
                "cv_accuracy_mean": m["cv_summary"]["accuracy"]["mean"],
                "cv_f1_macro_mean": m["cv_summary"]["f1_macro"]["mean"],
                "cv_f1_macro_std": m["cv_summary"]["f1_macro"]["std"],
                "test_accuracy": m["test_metrics"]["accuracy"],
                "test_precision_macro": m["test_metrics"]["precision_macro"],
                "test_recall_macro": m["test_metrics"]["recall_macro"],
                "test_f1_macro": m["test_metrics"]["f1_macro"],
                "test_f1_weighted": m["test_metrics"]["f1_weighted"],
                "test_roc_auc_ovr_macro": m["test_metrics"]["roc_auc_ovr_macro"],
            }
            for m in model_results
        ],
        "ablation_coursework_only": ablation,
        "total_pipeline_seconds": total_seconds,
    }

    save_best_model(best_pipeline, metadata)

    comparison_payload = {
        "model_version": MODEL_VERSION,
        "trained_at_utc": trained_at,
        "selection_criterion": metadata["selection_criterion"],
        "selected_model": best_name,
        "split_manifest": split_manifest,
        "feature_selection_summary": {
            "candidate_numeric": fs_report["candidate_numeric_count"],
            "selected_numeric": len(selected_numeric),
            "high_correlation_dropped": fs_report["high_correlation_dropped"],
            "low_variance_dropped": fs_report["low_variance_dropped"],
        },
        "models": model_results,
        "ablation_coursework_only": ablation,
    }
    (METRICS_DIR / "model_comparison.json").write_text(
        json.dumps(comparison_payload, indent=2), encoding="utf-8"
    )
    (METRICS_DIR / "evaluation_summary.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    logger.info("Training & evaluation pipeline completed in %.2fs.", total_seconds)
    return metadata


if __name__ == "__main__":
    train_and_evaluate()
