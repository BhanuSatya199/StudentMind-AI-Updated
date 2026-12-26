"""Model persistence, loading, and metadata registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib

from ml.config import (
    ALL_MODELS_DIR,
    BEST_MODEL_FILE,
    MODEL_METADATA_FILE,
    ensure_directories,
)


class ModelUnavailableError(RuntimeError):
    """Raised when a trained model artifact or metadata file is missing."""


def save_candidate_model(slug: str, pipeline: Any) -> Path:
    ensure_directories()
    target = ALL_MODELS_DIR / f"{slug}.joblib"
    joblib.dump(pipeline, target)
    return target


def save_best_model(pipeline: Any, metadata: Dict[str, Any]) -> Tuple[Path, Path]:
    ensure_directories()
    joblib.dump(pipeline, BEST_MODEL_FILE)
    MODEL_METADATA_FILE.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return BEST_MODEL_FILE, MODEL_METADATA_FILE


def is_model_available() -> bool:
    return BEST_MODEL_FILE.exists() and MODEL_METADATA_FILE.exists()


def load_best_model() -> Tuple[Any, Dict[str, Any]]:
    if not BEST_MODEL_FILE.exists():
        raise ModelUnavailableError(
            f"Trained model artifact not found at '{BEST_MODEL_FILE}'. "
            "Run the training pipeline (`python -m ml.training.train_models`) first."
        )
    if not MODEL_METADATA_FILE.exists():
        raise ModelUnavailableError(
            f"Model metadata not found at '{MODEL_METADATA_FILE}'. "
            "Run the training pipeline (`python -m ml.training.train_models`) first."
        )
    model = joblib.load(BEST_MODEL_FILE)
    metadata = json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
    return model, metadata


def load_model_metadata() -> Dict[str, Any]:
    if not MODEL_METADATA_FILE.exists():
        raise ModelUnavailableError(
            f"Model metadata not found at '{MODEL_METADATA_FILE}'."
        )
    return json.loads(MODEL_METADATA_FILE.read_text(encoding="utf-8"))
