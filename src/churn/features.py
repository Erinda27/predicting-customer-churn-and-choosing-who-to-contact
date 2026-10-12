"""Preprocessing and data splitting.

Leakage rules followed here:
* Every transformer (imputation medians, scaling means, category levels) lives inside
  a scikit-learn Pipeline and is fitted only when the pipeline is fitted, which is
  always on the training split.
* The split is made before any statistic is computed on the full data.
* Identifier columns are removed in cleaning, so they cannot be learned from.
* The test split is returned separately and is used only once, at the end.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from churn import config


def build_preprocessor(features: tuple[str, ...] | None = None) -> ColumnTransformer:
    """Imputation, scaling and one-hot encoding, built for the given feature subset.

    Unseen categories at prediction time are ignored (all-zero encoding) rather than
    raising an error, so a new label cannot crash the app.
    """
    features = tuple(features) if features is not None else config.FEATURES
    numeric = [c for c in config.NUMERIC_FEATURES if c in features]
    categorical = [c for c in config.CATEGORICAL_FEATURES if c in features]
    binary = [c for c in config.BINARY_FEATURES if c in features]

    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    binary_pipe = SimpleImputer(strategy="most_frequent")

    transformers = []
    if numeric:
        transformers.append(("num", numeric_pipe, numeric))
    if categorical:
        transformers.append(("cat", categorical_pipe, categorical))
    if binary:
        transformers.append(("bin", binary_pipe, binary))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)


@dataclass(frozen=True)
class Splits:
    """Stratified train / validation / test partitions. Indices are preserved."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series


def split_stratified(
    df: pd.DataFrame,
    seed: int = config.RANDOM_SEED,
    test_size: float = config.TEST_SIZE,
    val_size: float = config.VAL_SIZE,
) -> Splits:
    """Split into roughly 60/20/20 train/validation/test, stratified on the target."""
    y = df[config.TARGET].astype(int)
    X = df[list(config.FEATURES)]
    if y.value_counts().min() < 3:
        raise ValueError("Too few examples of one class to stratify a split (need at least 3 per class).")

    X_trval, X_test, y_trval, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )
    relative_val = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trval, y_trval, test_size=relative_val, stratify=y_trval, random_state=seed
    )
    return Splits(X_train, y_train, X_val, y_val, X_test, y_test)
