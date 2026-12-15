"""Cached loaders for the saved degradation + undercut models.

`train_and_validate.py` dumps these to `data/processed/*.joblib`. The app
imports these helpers so every page can load the same artifacts without
re-fitting.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import cast

import joblib

from pitwall.config import PROCESSED_DIR
from pitwall.models.degradation_curve import DegradationModel
from pitwall.models.undercut_classifier import UndercutClassifier

logger = logging.getLogger(__name__)

# SECURITY: .joblib files are pickles. Loading one executes arbitrary code, so
# only load artifacts this project produced (data/processed/ written by
# scripts/train_and_validate.py) -- never a file from an untrusted source.
DEG_MODEL_PATH = PROCESSED_DIR / "degradation_model.joblib"
UNDERCUT_MODEL_PATH = PROCESSED_DIR / "undercut_classifier.joblib"


def load_degradation_model(path: Path | str = DEG_MODEL_PATH) -> DegradationModel | None:
    """Return the trained DegradationModel, or None if it hasn't been built yet."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return cast(DegradationModel, joblib.load(p))
    except Exception:
        # A missing file is the normal "not trained yet" case (handled above).
        # Anything else (sklearn/lightgbm version mismatch, corrupt file) must
        # not be silent: the API would only report `loaded: false`.
        logger.exception("Failed to load model artifact %s", p)
        return None


def load_undercut_classifier(path: Path | str = UNDERCUT_MODEL_PATH) -> UndercutClassifier | None:
    """Return the trained UndercutClassifier, or None if it hasn't been built yet."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return cast(UndercutClassifier, joblib.load(p))
    except Exception:
        # A missing file is the normal "not trained yet" case (handled above).
        # Anything else (sklearn/lightgbm version mismatch, corrupt file) must
        # not be silent: the API would only report `loaded: false`.
        logger.exception("Failed to load model artifact %s", p)
        return None
