"""Central configuration for paths, constants, features, and diagnostic rules."""

from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
SAMPLE_DATA_DIR = DATA_DIR / "sample"

ML_DIR = PROJECT_ROOT / "ml"
SAVED_MODELS_DIR = ML_DIR / "saved_models"

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
METRICS_DIR = OUTPUTS_DIR / "metrics"
REPORTS_DIR = OUTPUTS_DIR / "reports"
FIGURES_DIR = OUTPUTS_DIR / "figures"

# Official OULAD source (The Open University on Figshare, DOI: 10.6084/m9.figshare.5081998)
OULAD_DOI = "10.6084/m9.figshare.5081998"
OULAD_LANDING_URL = "https://analyse.kmi.open.ac.uk/open_dataset"
OULAD_FIGSHARE_API = "https://api.figshare.com/v2/articles/5081998"
OULAD_ARCHIVE_NAME = "anonymisedData.zip"

REQUIRED_OULAD_FILES = [
    "courses.csv",
    "studentInfo.csv",
    "studentRegistration.csv",
    "assessments.csv",
    "studentAssessment.csv",
    "vle.csv",
    "studentVle.csv",
]

# Reproducibility
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Model registry
MODEL_VERSION = "1.0.0"
BEST_MODEL_FILE = SAVED_MODELS_DIR / "best_model.joblib"
MODEL_METADATA_FILE = SAVED_MODELS_DIR / "model_metadata.json"
ALL_MODELS_DIR = SAVED_MODELS_DIR / "candidates"

# Target definition derived strictly from official OULAD final_result
# 0 = Low Risk (Distinction, Pass)
# 1 = Medium Risk (Fail - remained enrolled but scored below pass threshold)
# 2 = High Risk (Withdrawn - disengaged / dropped out)
RISK_LABEL_MAP = {
    "Distinction": 0,
    "Pass": 0,
    "Fail": 1,
    "Withdrawn": 2,
}

CLASS_NAMES = {
    0: "Low",
    1: "Medium",
    2: "High",
}
CLASS_ORDER = [0, 1, 2]
CLASS_LABELS = ["Low", "Medium", "High"]

# Course-level ML feature sets
# All features are strictly derived from pre-final coursework (TMA/CMA),
# engagement logs (VLE), and student registration history.
# 'Exam' assessments, 'date_unregistration', and 'final_result' are excluded to prevent leakage.
NUMERIC_FEATURES = [
    "avg_tma_score",
    "avg_cma_score",
    "avg_assessment_score",
    "weighted_coursework_score",
    "min_assessment_score",
    "max_assessment_score",
    "score_std",
    "score_trend",
    "num_assessments_submitted",
    "num_tma_submitted",
    "num_cma_submitted",
    "submission_completion_rate",
    "late_submission_rate",
    "num_of_prev_attempts",
    "vle_active_days",
    "vle_total_clicks",
    "vle_clicks_per_active_day",
]

CATEGORICAL_FEATURES = [
    "code_module",
]

# Full extended feature list used in the comparative EDA/research experiment
EXTENDED_DEMOGRAPHIC_FEATURES = [
    "gender",
    "region",
    "highest_education",
    "imd_band",
    "age_band",
    "disability",
    "studied_credits",
]

# Explicit feature-selection thresholds
CORRELATION_THRESHOLD = 0.96
VARIANCE_THRESHOLD = 1e-5

# Topic-level & behavioral diagnostic engine thresholds (clearly separated from ML model)
# These rules operate ONLY on submitted topic-level & practice assessment evidence.
DIAGNOSTIC_THRESHOLDS = {
    # Topic weakness (accuracy on topic questions)
    "topic_high_error_accuracy": 0.50,      # < 50% accuracy => High severity weakness
    "topic_medium_error_accuracy": 0.70,    # 50-69.9% accuracy => Medium severity weakness
    "topic_min_questions": 2,               # Minimum questions for confident topic finding

    # Repeated mistakes (repeated incorrect answers within a topic or across attempts)
    "repeated_mistakes_high_count": 5,      # >= 5 wrong answers & >= 40% error rate
    "repeated_mistakes_medium_count": 3,    # >= 3 wrong answers & >= 30% error rate
    "repeated_error_rate_high": 0.45,
    "repeated_error_rate_medium": 0.30,

    # Inconsistent practice (sessions/week; 0-7 scale normalized as practice frequency)
    "practice_low_sessions_per_week": 2.0,     # < 2 sessions/week => High inconsistency
    "practice_medium_sessions_per_week": 4.0,  # 2 - 3.9 sessions/week => Medium inconsistency

    # Revision requirement (performance decline or borderline mastery)
    "revision_score_drop_high": 15.0,       # >= 15 pt drop vs previous assessment
    "revision_score_drop_medium": 7.0,      # 7 - 14.9 pt drop vs previous assessment
    "revision_borderline_score": 68.0,      # overall score < 68 warrants structured revision
}

# Transparent conversion from weekly practice frequency to OULAD VLE engagement estimates
# Used ONLY when raw VLE clickstream logs are not uploaded via the interactive form.
# Computed empirically during training from OULAD training-split quantiles and stored in metadata.
DEFAULT_VLE_MAPPING_NOTE = (
    "When raw VLE click logs are unavailable at inference time, practice frequency "
    "(sessions/week) is transparently scaled using training-set VLE active-day and "
    "click-rate distributions. This approximation is surfaced in the API response."
)


def ensure_directories() -> None:
    """Create all required project directories if they do not exist."""
    for directory in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        SAMPLE_DATA_DIR,
        SAVED_MODELS_DIR,
        ALL_MODELS_DIR,
        METRICS_DIR,
        REPORTS_DIR,
        FIGURES_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
