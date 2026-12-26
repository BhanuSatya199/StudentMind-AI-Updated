# StudentMind AI

**AI-Based Student Problem Diagnosis and Personalized Learning Support System**

StudentMind AI is a research-quality, single-page Machine Learning application built for final-year B.Tech Computer Science and Engineering. It combines **course-level academic risk prediction** trained on the official **Open University Learning Analytics Dataset (OULAD)** with a transparent, **evidence-based topic-level diagnosis engine** that identifies:

1. **Topic Weakness**
2. **Repeated Mistakes**
3. **Inconsistent Practice**
4. **Revision Requirement**

---

## Key Features
- **Genuine OULAD ML Pipeline**: Downloads, verifies (MD5), inspects, cleans, and processes all 7 official OULAD CSV tables (32,593 enrollments, 10.66M VLE logs).
- **Strict Leakage Prevention**: Excludes final `Exam` rows and `date_unregistration`, uses `GroupShuffleSplit` by `id_student` (`0` overlap), and fits all preprocessing and feature selection strictly on training folds.
- **4 Compared Algorithms**: Logistic Regression, Decision Tree, Random Forest, and XGBoost evaluated with 5-fold `StratifiedGroupKFold`.
- **Explainable Predictions**: Local and global SHAP (`TreeExplainer`) attributions surfaced directly in the UI and saved as figures.
- **Honest Evidence Separation**: Clearly distinguishes OULAD-trained ML risk predictions from rule-based topic diagnostics computed from submitted responses.
- **Minimal Single-Page UI**: White-and-navy ML classifier interface served directly by FastAPI on one page.

---

## Verified Model Results (OULAD Holdout Test Set — 6,471 Enrollments, 0 Student Overlap)

| Model | 5-Fold CV Macro F1 | Test Accuracy | Test Macro F1 | Test Weighted F1 | ROC-AUC (OvR) |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7228 ± 0.0052 | 0.7744 | 0.7275 | 0.7755 | 0.9052 |
| Decision Tree | 0.7155 ± 0.0048 | 0.7616 | 0.7177 | 0.7654 | 0.8953 |
| Random Forest | 0.7340 ± 0.0061 | 0.7869 | 0.7329 | 0.7828 | 0.9122 |
| **XGBoost (Selected)** | **0.7342 ± 0.0066** | **0.7852** | **0.7357** | **0.7839** | **0.9115** |

Per-class test F1 (XGBoost): **Low = 0.9171**, **Medium = 0.5230**, **High = 0.7672**.

---

## Windows Quick Start

### 1. Automated Setup (downloads OULAD, trains models, builds UI, verifies API)
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\setup.ps1
```

### 2. Start the Application
```powershell
.\run_app.ps1
```
Open **http://127.0.0.1:8000** in your browser. Interactive Swagger API docs are available at **http://127.0.0.1:8000/docs**.

### 3. Run Automated Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## API Endpoints
- `GET /health` — Service health, model load status, and version.
- `POST /predict` — Runs validated ML risk prediction, SHAP attributions, evidence-based diagnosis, recommendations, and returns a 6-stage `pipeline_trace`.
- `GET /model-info` — Selected model metadata, feature definitions, and dataset summary.
- `GET /model-metrics` — Full evaluation metrics, model comparison table, confusion matrix, and ablation results.
- `GET /research-audit` — Validation integrity, ablation deltas, per-class model comparison, synthetic recommendation audit, and LLM non-applicability status.
- `GET /sample-scenarios` — 5 clearly labelled synthetic demo inputs for testing.
- `GET /figures/{filename}` — Serves generated Matplotlib/Seaborn evaluation plots.
- `GET /human-eval/question-bank` — Verified, manually authored pre/post CS assessment items (answer keys hidden).
- `POST /human-eval/pre-test` / `intervention` / `post-test` — Anonymized, consent-gated human evaluation workflow (SQLite-backed).
- `GET /human-eval/records` / `analytics` / `report?format=csv|json` — Strictly separated real vs. synthetic study analytics, paired t-test, Wilcoxon signed-rank, Cohen's `dz`, and downloadable reports.
- `DELETE /human-eval/synthetic` — Purge synthetic test entries without touching real records.

## Reviewer Objection Status Summary
- **Human Evaluation**: Full Pre-test → Intervention → Post-test & statistical analysis module implemented (`PENDING` real classroom/lab participants; zero fabricated data).
- **Architectural Integration**: Unified React → FastAPI → Pydantic → XGBoost → SHAP → Diagnosis → Recommendations flow verified end-to-end with live 6-stage `pipeline_trace`.
- **Research Novelty**: Does **not** claim a novel ML algorithm; contribution is the integrated, leakage-free diagnostic framework backed by ablation deltas, per-class comparisons, and measurable recommendation audit.
- **LLM Validation**: **NOT APPLICABLE** — codebase audit and automated test confirm zero Gemini/OpenAI/LLM dependencies.

---

## License & Dataset Citation
- Official OULAD dataset: Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). *Open University Learning Analytics dataset*. Scientific Data 4, 170171. DOI: `10.6084/m9.figshare.5081998` (CC-BY 4.0).
