# ML & Diagnosis Methodology — StudentMind AI

## 1. Leakage Prevention Protocol
1. **Excluded final Exams**: Only `TMA` (Tutor-Marked) and `CMA` (Computer-Marked) assessments (182 of 206 total assessments) are aggregated. The 24 `Exam` rows are dropped because exam results directly leak `final_result`.
2. **Excluded withdrawal timestamps**: `date_unregistration` is removed completely prior to feature engineering.
3. **Target isolation**: `final_result` is used solely to derive `risk_label` (0/1/2).
4. **Student-grouped splitting**: Because 3,538 students enroll in more than one module, we use `GroupShuffleSplit(test_size=0.20, random_state=42)` grouped by `id_student`. Verified overlap = **0 students** (`23,028` train students / `26,122` rows; `5,757` test students / `6,471` rows).
5. **Fold-safe preprocessing**: All imputation (`SimpleImputer`), scaling (`StandardScaler` for Logistic Regression), and encoding (`OneHotEncoder`) live inside scikit-learn `Pipeline` / `ColumnTransformer` objects fitted strictly on training folds.
6. **Training-only feature selection**: Variance thresholding, Mutual Information ranking, and pairwise correlation pruning (`|r| >= 0.96`) are executed strictly on `train_df`.

## 2. Engineered Features (17 Numeric + 1 Categorical)
All 17 numeric features passed variance and correlation checks (`0` dropped):

- **Coursework scores**: `avg_tma_score`, `avg_cma_score`, `avg_assessment_score`, `weighted_coursework_score`, `min_assessment_score`, `max_assessment_score`, `score_std`, `score_trend`
- **Submission behavior**: `num_assessments_submitted`, `num_tma_submitted`, `num_cma_submitted`, `submission_completion_rate`, `late_submission_rate`
- **Prior history**: `num_of_prev_attempts`
- **VLE engagement**: `vle_active_days`, `vle_total_clicks`, `vle_clicks_per_active_day`
- **Categorical context**: `code_module` (`AAA`–`GGG`)

### Top Mutual Information Features (Training Split)
1. `submission_completion_rate`: `0.51863`
2. `num_assessments_submitted`: `0.42685`
3. `num_tma_submitted`: `0.39100`
4. `score_std`: `0.37319`
5. `weighted_coursework_score`: `0.36477`
6. `avg_assessment_score`: `0.35251`
7. `vle_active_days`: `0.33495`

## 3. Interactive Inference Mapping Note
When raw VLE clickstream logs are not provided via the single-page assessment form, the student's reported weekly practice frequency (`0–7+ sessions/week`) is mapped to OULAD-scale `vle_active_days` and `vle_total_clicks` using training-split quantiles (`p10=0.0`, `p50=40.0`, `p90=136.0`, median `16.32` clicks/day). This estimation is explicitly flagged in the API response (`feature_transparency.vle_engagement_estimated = true`).

## 4. Class Imbalance Handling
Class distribution is moderately imbalanced (Low: `47.20%`, Medium: `21.64%`, High: `31.16%`). To avoid ignoring the minority `Medium (Fail)` class:
- Logistic Regression / Decision Tree: `class_weight='balanced'`
- Random Forest: `class_weight='balanced_subsample'`
- XGBoost: per-fold `compute_sample_weight('balanced', y_train)`

## 5. Model Selection Criterion
All 4 models were evaluated using **5-fold `StratifiedGroupKFold`** grouped by `id_student` inside the training split. The deployed model was selected strictly by highest **mean 5-fold CV Macro F1-score** (without peeking at the holdout test set).

## 6. Evidence-Based Diagnosis Criteria (Non-ML Layer)
Clearly separated from the OULAD ML model:

| Category | Evidence Rule | Severity Mapping |
|---|---|---|
| **Topic Weakness** | Topic accuracy on `>= 2` questions | `< 50%` = High; `50–69.9%` = Medium |
| **Repeated Mistakes** | Incorrect count & error rate (topic-level or overall fallback) | `>= 5` wrong & `>= 45%` err = High; `>= 3` wrong & `>= 30%` err = Medium |
| **Inconsistent Practice** | Weekly study sessions (or score spread `>= 25` pts) | `< 2.0`/wk = High; `2.0–3.9`/wk = Medium |
| **Revision Requirement** | Score drop vs previous score, or avg `< 68`, or weak topics | Drop `>= 15` pts or avg `< 50` = High; drop `7–14.9` pts or borderline = Medium |

Every finding outputs: `category`, `topic`, `severity`, `source`, `evidence`, `explanation`, and `recommended_action`.

## 7. Reproducible Research Audit & Recommendation Evaluation
Executed via `python -m ml.evaluation.research_audit` (persisted to `outputs/metrics/research_audit.json`, exposed at `GET /research-audit`):
- Verifies zero student overlap (`0`) and excluded leakage columns (`final_result`, `date_unregistration`, `Exam assessments`).
- Quantifies the **Coursework-only vs. Coursework + VLE** ablation delta (`+0.0048` Accuracy, `+0.0048` Macro F1, `+0.0045` ROC-AUC, `-0.0115` log-loss).
- Audits diagnosis coverage, evidence traceability, deterministic consistency, and topic relevance across the 5 synthetic verification scenarios (clearly labelled as *NOT real student effectiveness*; human usefulness rating stays `PENDING_HUMAN_VALIDATION`).
- Confirms `llm_validation_status = NOT_APPLICABLE` (zero LLM dependencies).
