"""Model definitions, tuning, calibration and artefact persistence.

* Baseline: logistic regression with balanced class weights.
* Boosted: LightGBM (falls back to scikit-learn HistGradientBoosting if LightGBM
  cannot be imported), tuned by stratified k-fold randomised search on PR-AUC.
* Calibration: sigmoid (Platt) calibration fitted on training data via internal CV,
  so the validation set is reserved for threshold selection and the test set stays
  untouched until the very end.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from churn import config
from churn.features import build_preprocessor

try:  # LightGBM is preferred; fall back if the wheel is unavailable on this platform.
    from lightgbm import LGBMClassifier

    BOOSTER_BACKEND = "lightgbm"
except Exception:  # pragma: no cover - exercised only when LightGBM is missing
    # LightGBM can fail to *load* as well as to install (e.g. macOS without libomp).
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits

    BOOSTER_BACKEND = "sklearn-hist-gradient-boosting"
    # On a ~6,000-row table OpenMP threading costs far more than it saves: one fit took
    # ~75 s multi-threaded vs ~4 s single-threaded in testing. One thread also keeps
    # results bit-for-bit reproducible. Applies for the life of the process.
    threadpool_limits(limits=1, user_api="openmp")


LGBM_SEARCH_SPACE: dict[str, list[Any]] = {
    "n_estimators": [200, 400, 800],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "num_leaves": [15, 31, 63],
    "min_child_samples": [10, 20, 40],
    "subsample": [0.7, 0.85, 1.0],
    "colsample_bytree": [0.7, 0.85, 1.0],
    "reg_lambda": [0.0, 1.0, 5.0],
    "class_weight": [None, "balanced"],
}

HGB_SEARCH_SPACE: dict[str, list[Any]] = {
    "max_iter": [200, 400, 800],
    "learning_rate": [0.01, 0.03, 0.05, 0.1],
    "max_leaf_nodes": [15, 31, 63],
    "min_samples_leaf": [10, 20, 40],
    "l2_regularization": [0.0, 1.0, 5.0],
    "class_weight": [None, "balanced"],
}


def search_space() -> dict[str, list[Any]]:
    """Hyperparameter search space for the active booster backend."""
    return dict(LGBM_SEARCH_SPACE if BOOSTER_BACKEND == "lightgbm" else HGB_SEARCH_SPACE)


def make_booster(seed: int = config.RANDOM_SEED, **params: Any):
    """Create a boosted classifier with the given hyperparameters."""
    if BOOSTER_BACKEND == "lightgbm":
        return LGBMClassifier(
            random_state=seed, n_jobs=1, verbose=-1, subsample_freq=1, **params
        )
    mapped = dict(params)
    if "n_estimators" in mapped:
        mapped["max_iter"] = mapped.pop("n_estimators")
    if "num_leaves" in mapped:
        mapped["max_leaf_nodes"] = mapped.pop("num_leaves")
    mapped.pop("subsample", None)
    mapped.pop("colsample_bytree", None)
    mapped.pop("min_child_samples", None)
    mapped.pop("reg_lambda", None)
    return HistGradientBoostingClassifier(random_state=seed, **mapped)


def build_baseline(features: tuple[str, ...] | None = None, seed: int = config.RANDOM_SEED) -> Pipeline:
    """Logistic regression with balanced class weights, inside a full pipeline."""
    return Pipeline(
        [
            ("prep", build_preprocessor(features)),
            (
                "clf",
                LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed),
            ),
        ]
    )


def build_boosted(
    features: tuple[str, ...] | None = None,
    seed: int = config.RANDOM_SEED,
    **params: Any,
) -> Pipeline:
    """Boosted classifier inside a full pipeline. ``params`` are hyperparameters."""
    if not params:
        params = (
            {"n_estimators": 400, "learning_rate": 0.03, "num_leaves": 31, "class_weight": "balanced"}
            if BOOSTER_BACKEND == "lightgbm"
            else {"max_iter": 400, "learning_rate": 0.03, "max_leaf_nodes": 31, "class_weight": "balanced"}
        )
    return Pipeline([("prep", build_preprocessor(features)), ("clf", make_booster(seed, **params))])


def tune_boosted(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_iter: int = config.SEARCH_ITERATIONS,
    cv_folds: int = config.CV_FOLDS,
    seed: int = config.RANDOM_SEED,
    features: tuple[str, ...] | None = None,
) -> RandomizedSearchCV:
    """Randomised search with stratified k-fold CV, scored by average precision (PR-AUC).

    Fitting happens on training data only. The validation split is never used here.
    """
    base = build_boosted(features, seed)
    param_dist = {f"clf__{k}": v for k, v in search_space().items()}
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=n_iter,
        scoring="average_precision",
        cv=cv,
        random_state=seed,
        n_jobs=1,  # single-threaded keeps results bit-for-bit reproducible
        refit=True,
        error_score="raise",
    )
    search.fit(X_train, y_train)
    return search


def calibrate(estimator: Pipeline, X_train: pd.DataFrame, y_train: pd.Series,
              cv_folds: int = config.CV_FOLDS, seed: int = config.RANDOM_SEED) -> CalibratedClassifierCV:
    """Sigmoid calibration fitted on training data with internal stratified CV."""
    cal = CalibratedClassifierCV(
        estimator=clone(estimator),
        method="sigmoid",
        cv=StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed),
    )
    cal.fit(X_train, y_train)
    return cal


def predict_churn_proba(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Probability of churn (class 1) for each row, validated to lie in [0, 1]."""
    proba = np.asarray(model.predict_proba(X))[:, 1]
    if proba.shape[0] != len(X):
        raise ValueError("Model returned a different number of predictions than rows supplied.")
    if np.any(~np.isfinite(proba)) or np.any((proba < 0) | (proba > 1)):
        raise ValueError("Model returned probabilities outside [0, 1].")
    return proba


def save_bundle(bundle: dict[str, Any], path: str | Path = config.MODEL_BUNDLE_PATH) -> Path:
    """Persist the deployable bundle (model, threshold, metadata) with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path: str | Path = config.MODEL_BUNDLE_PATH) -> dict[str, Any]:
    """Load a saved bundle, with a helpful message when it has not been trained yet."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No trained model found at '{path}'. Train one first with: python -m churn.train --synthetic"
        )
    return joblib.load(path)
