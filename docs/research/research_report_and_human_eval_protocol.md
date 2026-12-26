# Research Report — AI-Based Student Problem Diagnosis and Personalized Learning Support System

**Application Name**: StudentMind AI  
**Project Level**: Final-Year B.Tech Computer Science and Engineering  
**Dataset**: Official Open University Learning Analytics Dataset (OULAD, DOI: `10.6084/m9.figshare.5081998`)  

---

## Abstract
Traditional academic tracking systems primarily surface aggregate scores after examinations, offering limited early warning and little diagnostic clarity on *why* a student is struggling. StudentMind AI integrates supervised machine learning on the Open University Learning Analytics Dataset (OULAD; 32,593 enrollments, 28,785 unique students, 10.66M VLE interaction logs) with a transparent, evidence-based topic-level diagnostic engine. Using strict leakage prevention—excluding final exams, withdrawal timestamps, and enforcing zero student overlap between training and test splits—four classifiers (Logistic Regression, Decision Tree, Random Forest, XGBoost) were benchmarked via 5-fold `StratifiedGroupKFold`. **XGBoost** achieved the highest cross-validation Macro F1 (`0.7342 ± 0.0066`) and holdout test Macro F1 (`0.7357`), with `78.52%` accuracy and `0.9115` macro OvR ROC-AUC. Local and global SHAP (`TreeExplainer`) attributions provide interpretable explanations alongside evidence-linked recommendations covering Topic Weakness, Repeated Mistakes, Inconsistent Practice, and Revision Requirement.

## 1. Introduction & Problem Statement
Students often receive feedback that states *what* grade they earned without explaining *which* learning behaviors or conceptual gaps caused poor performance. Early risk detection alone is insufficient for remediation unless paired with specific, actionable guidance grounded in observable evidence.

## 2. Objectives
1. Predict course-level academic learning risk (**Low**, **Medium**, **High**) using real, leakage-free machine learning trained on OULAD.
2. Diagnose four distinct learning difficulties from submitted assessment evidence: **Topic Weakness**, **Repeated Mistakes**, **Inconsistent Practice**, and **Revision Requirement**.
3. Provide transparent explainability via SHAP attributions and evidence-cited diagnostic findings.
4. Generate targeted, non-random personalized learning recommendations mapped directly to identified weaknesses.
5. Deliver a clean, single-page ML inference tool backed by a modular, thoroughly tested Python/FastAPI architecture.

## 3. Existing vs. Proposed System
- **Existing Systems**: Often rely on opaque single scores, static thresholds, or claim end-to-end ML on fabricated question-level data. Many student-risk projects also suffer from data leakage (including exam scores, withdrawal dates, or random splits that place the same student in both train and test sets).
- **Proposed System (StudentMind AI)**: Enforces strict separation between OULAD-trained ML risk prediction and submitted topic-level rule diagnosis; prevents leakage via student-grouped splitting and exam exclusion; compares four algorithms rigorously; serves real-time SHAP explanations via FastAPI in a minimal single-page UI.

## 4. Experimental Results (Actual Holdout & CV Metrics)

Validation setup: `GroupShuffleSplit(id_student)` 80/20 holdout (`26,122` train / `6,471` test, `0` overlapping students) + 5-fold `StratifiedGroupKFold` on training data.

| Model | CV Macro F1 (5-Fold) | Test Accuracy | Test Macro Precision | Test Macro Recall | Test Macro F1 | Test Weighted F1 | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7228 ± 0.0052 | 0.7744 | 0.7283 | 0.7271 | 0.7275 | 0.7755 | 0.9052 |
| Decision Tree | 0.7155 ± 0.0048 | 0.7616 | 0.7176 | 0.7187 | 0.7177 | 0.7654 | 0.8953 |
| Random Forest | 0.7340 ± 0.0061 | 0.7869 | 0.7347 | 0.7326 | 0.7329 | 0.7828 | 0.9122 |
| **XGBoost (Selected)** | **0.7342 ± 0.0066** | **0.7852** | **0.7360** | **0.7357** | **0.7357** | **0.7839** | **0.9115** |

### Selected Model (XGBoost) Per-Class Holdout Performance
| Risk Class | Precision | Recall | F1-Score | Support |
|---|---:|---:|---:|---:|
| **Low** (Distinction/Pass) | 0.9143 | 0.9199 | 0.9171 | 3,073 |
| **Medium** (Fail) | 0.5335 | 0.5128 | 0.5230 | 1,443 |
| **High** (Withdrawn) | 0.7600 | 0.7744 | 0.7672 | 1,955 |

### Confusion Matrix (Holdout Test Set, Rows = Actual, Cols = Predicted)
| Actual \ Predicted | Low | Medium | High |
|---|---:|---:|---:|
| **Low** | 2,827 | 233 | 13 |
| **Medium** | 238 | 740 | 465 |
| **High** | 27 | 414 | 1,514 |

### Ablation Study: Coursework-Only vs. Coursework + VLE Engagement (XGBoost)
| Configuration | Test Accuracy | Test Macro F1 | Test Weighted F1 | ROC-AUC (OvR) | Log Loss |
|---|---:|---:|---:|---:|---:|
| Coursework-only (14 numeric features) | 0.7804 | 0.7309 | 0.7795 | 0.9070 | 0.4698 |
| **Coursework + VLE (17 numeric features)** | **0.7852** | **0.7357** | **0.7839** | **0.9115** | **0.4583** |

Adding VLE clickstream engagement features consistently improves accuracy (+0.48 pp), Macro F1 (+0.48 pp), ROC-AUC (+0.0045), and probability log-loss (-0.0115).

## 5. Explainability Analysis (SHAP `TreeExplainer`)
Top global mean `|SHAP|` contributors on the holdout test sample:
1. `submission_completion_rate` (`1.33210`)
2. `vle_active_days` (`0.26606`)
3. `weighted_coursework_score` (`0.20949`)
4. `num_assessments_submitted` (`0.16645`)
5. `num_tma_submitted` (`0.15313`)
6. `vle_total_clicks` (`0.12234`)

Generated visual reports are stored in `outputs/figures/` (`class_distribution.png`, `eda_score_vs_risk.png`, `model_comparison.png`, `confusion_matrix.png`, `feature_importance.png`, `shap_summary.png`).

## 6. Limitations
1. **No question-level labels in OULAD**: Topic-level diagnosis relies on transparent diagnostic rules applied to user-submitted responses rather than supervised ML on question logs.
2. **Medium (Fail) vs. High (Withdrawn) overlap**: Students who disengage late in the term exhibit coursework completion patterns similar to failing students, resulting in lower F1 for `Medium` (`0.5230`) than `Low` (`0.9171`).
3. **Interactive VLE approximation**: When raw VLE logs are not provided via the UI, practice frequency is mapped to OULAD VLE quantiles; direct LMS integration would eliminate this approximation.
4. **End-of-coursework aggregation**: Future work should evaluate fixed early-week snapshots (e.g., Week 4, Week 8, Week 12) for strictly temporal early warning.

## 7. Human Evaluation Module & Protocol (Real Study: PENDING)
> **Status**: **PENDING_REAL_WORLD_VALIDATION** — Technical infrastructure is fully implemented and tested inside the application (SQLite-backed Pre-test → Intervention → Post-test workflow, verified matched-difficulty CS question bank, paired t-test, Wilcoxon signed-rank, Cohen's `dz`, CSV/JSON report export, and live dashboard). **No real human participants have been recruited, and zero fake study results exist.**

Implemented study safeguards:
- Mandatory informed consent flag enforced by API validation (`HTTP 422` if omitted/false).
- Anonymized participant IDs only (email addresses rejected by validation).
- Strict database flag (`is_synthetic`) ensuring synthetic software-verification entries never mix into real-study analytics.

Proposed controlled pre/post study protocol:
1. **Ethical Approval & Consent**: Obtain institutional review approval and informed consent from consenting undergraduate students.
2. **Pre-Test**: Administer the verified topic-based pre-test (`dbms_normalization`, `dsa_trees_recursion`, or `os_scheduling_deadlocks`).
3. **Diagnosis**: Collect topic-level responses and coursework indicators through StudentMind AI; record predicted risk, flagged problem categories, and SHAP explanations.
4. **Personalized Intervention**:
   - Intervention group follows StudentMind AI evidence-linked recommendations (completion status, duration in minutes, and notes logged directly in the app).
   - Control group follows standard generic study revision materials.
5. **Post-Test**: Administer the matched-difficulty post-test covering identical learning objectives.
6. **Computed Statistical Metrics**: Individual learning gain (`Post - Pre`), Hake's normalized gain (`(Post - Pre) / (100 - Pre)`), mean/median/std, percentage improvement (when `pre_mean > 0`), paired t-test, Wilcoxon signed-rank test, and Cohen's `dz` effect size.

## 8. Diagnosis & Recommendation Audit (Synthetic Verification)
To evaluate system behavior reproducibly without claiming real student learning gains, `ml/evaluation/research_audit.py` audits the live diagnosis & recommendation engine across 5 synthetic scenarios:
- **Diagnosis Coverage Rate**: `100.0%` (`1.0`) of expected problem categories detected.
- **Findings Evidence Traceability**: `100.0%` (`1.0`) cite quantitative evidence.
- **Recommendations Evidence Traceability**: `100.0%` (`1.0`) linked to diagnostic evidence.
- **Deterministic Consistency**: `100.0%` (`1.0`) identical output across repeated runs.
- **Topic Relevance**: `100.0%` (`1.0`) of topic-level recommendations match exact diagnosed weak/error topics.
- **Recommendation Usefulness (Human Rating)**: **`PENDING_HUMAN_VALIDATION`**.

## 9. LLM Validation Status (Reviewer Objection #4)
**Status: `NOT APPLICABLE`**  
A full codebase scan (verified by `tests/test_integration_and_llm.py`) confirms that **no Gemini, OpenAI, Anthropic, Groq, LangChain, or other LLM** is imported, configured, or used anywhere in StudentMind AI. All predictions come from the local OULAD-trained XGBoost pipeline with SHAP attributions, all recommendations come from deterministic evidence-linked rules, and all pre/post evaluation items are manually authored with verified answer keys.

## 10. Research Contribution Framing (Reviewer Objection #3)
StudentMind AI **does not claim a novel ML algorithm** (Logistic Regression, Decision Tree, Random Forest, and XGBoost are standard baselines). Its contribution lies in the **integrated, leakage-free, explainable diagnostic framework** combining OULAD-trained course-level risk prediction, strict student-grouped validation (`0` overlap), SHAP attributions, transparent topic-level problem diagnosis, deterministic evidence-linked recommendations, and built-in empirical human-evaluation infrastructure.

## 11. Future Scope
- Temporal early-warning checkpoints (Week 4 / 8 / 12 snapshot models).
- Direct LMS API integration (Moodle/Canvas) to feed real clickstream and quiz-item logs.
- Optional calibrated probability post-processing (isotonic / Platt scaling).
- Validated multi-cohort human intervention study per Section 7.
