# System Architecture — StudentMind AI

## 1. Design Philosophy
StudentMind AI is structured as a **research-grade single-page ML inference tool** (not a multi-page website). The user-facing interface is intentionally minimal, responsive, and focused on entering assessment evidence and inspecting real-time predictions, explanations, and recommendations.

## 2. End-to-End Architecture

```text
+-------------------------------------------------------------------+
|              Single-Page React UI (StudentMind AI)                |
|   Assessment Form  |  Quick Synthetic Examples  |  Result Panel   |
|          Compact Expandable Model Insights & Figures              |
+------------------------------+------------------------------------+
                               | HTTP / JSON (REST)
                               v
+-------------------------------------------------------------------+
|                  FastAPI ML Service (app/api/)                    |
|   GET /health   POST /predict   GET /model-info   /model-metrics  |
|   GET /sample-scenarios         GET /figures/{name}               |
+------------------------------+------------------------------------+
                               |
                               v
+-------------------------------------------------------------------+
|               Preprocessing Pipeline (sklearn)                    |
|   SimpleImputer (median / mode) + OneHotEncoder (code_module)     |
+------------------------------+------------------------------------+
                               |
              +----------------+----------------+
              |                                 |
              v                                 v
+---------------------------+     +---------------------------------+
|   Trained ML Model        |     |   Evidence-Based Diagnosis      |
|   XGBoost (OULAD)         |     |   Engine (Rule-Based, Separate) |
|   - Risk Class (L/M/H)    |     |   - Topic Weakness              |
|   - Probabilities         |     |   - Repeated Mistakes           |
|   - SHAP TreeExplainer    |     |   - Inconsistent Practice       |
+-------------+-------------+     |   - Revision Requirement        |
              |                   +----------------+----------------+
              |                                    |
              +-----------------+------------------+
                                v
+-------------------------------------------------------------------+
|  Unified JSON Response: Prediction + SHAP + Evidence + Actions    |
+-------------------------------------------------------------------+
```

## 3. Component Responsibilities
- **`ml/data_collection/download_oulad.py`**: Official Figshare/KMi downloader with MD5 verification and extraction checks.
- **`ml/preprocessing/`**: Table inspection and chunked relational aggregation (`studentVle.csv` = 10.65M rows).
- **`ml/feature_engineering/`**: `GroupShuffleSplit` by `id_student`, training-only feature reference stats, and variance/MI/correlation selection.
- **`ml/training/`**: Trains Logistic Regression, Decision Tree, Random Forest, and XGBoost with 5-fold `StratifiedGroupKFold`.
- **`ml/evaluation/`**: Multi-class metrics, CV aggregation, ablation study, and 6 Matplotlib/Seaborn charts.
- **`ml/explainability/explainer.py`**: SHAP `TreeExplainer` / `LinearExplainer` for global and per-prediction attributions.
- **`ml/prediction/predictor.py`**: Feature vector builder, transparency metadata, inference latency timing, and SHAP local output.
- **`ml/prediction/diagnosis_engine.py`**: Evidence-linked diagnostic findings across 4 learning problem categories.
- **`app/api/`**: Strict Pydantic v2 validation, HTTP 503 missing-model handling, live 6-stage `pipeline_trace` on `POST /predict`, `/research-audit`, `/human-eval/*`, and static serving of the built React SPA.
- **`app/frontend/`**: Single-page React 18 + Vite UI styled in minimal white and navy, including expandable Model Insights / Research Audit and Human Evaluation panels.
- **`ml/evaluation/question_bank.py` & `human_evaluation.py`**: Deterministic, manually authored pre/post CS question bank and SQLite-backed learning-gain analytics (paired t-test, Wilcoxon, Cohen's `dz`) with strict real-vs-synthetic separation.
- **`ml/evaluation/research_audit.py`**: Reproducible ablation deltas, per-class comparison, synthetic diagnosis/recommendation audit, and verified LLM non-applicability report.

## 4. LLM Dependency Verification
Codebase-wide inspection confirms **zero** Gemini, OpenAI, Anthropic, Groq, or LangChain dependencies. Quiz items in the human evaluation module are manually authored with verified answer keys. No external LLM API key is required.
