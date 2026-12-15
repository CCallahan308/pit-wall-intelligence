"""Undercut success classifier.

Question: at the current race state, will pitting NOW gain net track position
within the next 5 laps vs. staying out?

Model:
  - LightGBM gradient boosting
  - Isotonic calibration via cross-fitting (group-aware when `groups` is given to
    fit(), so stops from one race never sit on both sides of a calibration fold)
  - SHAP global + per-prediction explanations (used in the Streamlit app)

Features (all engineered from stint + lap data):
  - gap_ahead_s, gap_behind_s
  - tyre_age, tyre_age_delta_vs_ahead, tyre_age_delta_vs_behind
  - compound, compound_ahead, compound_behind
  - current_deg_slope, expected_fresh_pace_delta
  - laps_remaining, race_progress_pct
  - sc_prob_next_5  (Poisson rate by circuit)
  - pit_loss_circuit_s
  - track_evolution_s_per_lap

Target: did the driver gain net positions within 5 laps post-pit, on actual
historical stops? Negative class = stops that LOST positions; positive class
= stops that GAINED.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold

FEATURE_COLS: list[str] = [
    "gap_ahead_s",
    "gap_behind_s",
    "tyre_age",
    "tyre_age_delta_vs_ahead",
    "tyre_age_delta_vs_behind",
    "compound_idx",
    "current_deg_slope",
    "expected_fresh_pace_delta",
    "laps_remaining",
    "race_progress_pct",
    "sc_prob_next_5",
    "pit_loss_circuit_s",
    "track_evolution_s_per_lap",
]


CALIBRATION_FOLDS = 5


def grouped_calibration_folds(
    y: pd.Series | np.ndarray,
    groups: pd.Series | np.ndarray,
    n_splits: int = CALIBRATION_FOLDS,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """GroupKFold (train, test) positional index pairs for CalibratedClassifierCV.

    No group id appears on both sides of any fold. The number of folds is
    capped at the number of distinct groups (GroupKFold requires that).
    """
    groups = np.asarray(groups)
    if len(groups) != len(y):
        raise ValueError(f"groups ({len(groups)}) and y ({len(y)}) must have the same length")
    k = min(n_splits, len(np.unique(groups)))
    if k < 2:
        raise ValueError("need at least 2 distinct groups for grouped calibration")
    return [(tr, te) for tr, te in GroupKFold(n_splits=k).split(np.zeros(len(groups)), y, groups)]


@dataclass
class UndercutClassifier:
    model: CalibratedClassifierCV | None = None
    feature_cols: list[str] = field(default_factory=lambda: list(FEATURE_COLS))
    metrics: dict = field(default_factory=dict)

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        groups: pd.Series | np.ndarray | None = None,
    ) -> UndercutClassifier:
        """Fit LightGBM + isotonic calibration.

        `groups` (one id per row of X, e.g. year+round of the race) makes the
        calibration folds group-aware. Without it the folds are sklearn's
        default stratified, non-grouped K-fold, which mixes stops from the same
        race across the calibration split; pass it whenever race ids exist.
        """
        base = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=0.1,
            objective="binary",
            random_state=42,
            n_jobs=-1,
            # Bit-for-bit reproducible training regardless of thread count.
            deterministic=True,
            force_row_wise=True,
            verbose=-1,
        )
        cv: int | list[tuple[np.ndarray, np.ndarray]] = CALIBRATION_FOLDS
        if groups is not None:
            cv = grouped_calibration_folds(y, groups)
        self.model = CalibratedClassifierCV(base, method="isotonic", cv=cv)
        self.model.fit(X[self.feature_cols], y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert self.model is not None, "fit() the model first"
        return np.asarray(self.model.predict_proba(X[self.feature_cols])[:, 1])

    def evaluate(self, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
        proba = self.predict_proba(X)
        auc = roc_auc_score(y, proba)
        brier = brier_score_loss(y, proba)
        self.metrics = {"auc": float(auc), "brier": float(brier), "n": len(y)}
        return self.metrics

    def save(self, path: str | Path) -> None:
        import joblib

        joblib.dump(
            {"model": self.model, "feature_cols": self.feature_cols, "metrics": self.metrics}, path
        )

    @classmethod
    def load(cls, path: str | Path) -> UndercutClassifier:
        import joblib

        blob = joblib.load(path)
        obj = cls(
            model=blob["model"], feature_cols=blob["feature_cols"], metrics=blob.get("metrics", {})
        )
        return obj
