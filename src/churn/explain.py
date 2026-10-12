"""Explainability: SHAP for the boosted model, permutation importance as a cross-check.

Wording matters. These methods show what the model relies on to make predictions.
They do NOT show what causes customers to leave. A feature can be predictive without
being causal (for example, number of products may reflect how the bank sells, not
why people leave).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline


def transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Names of the columns the classifier actually sees (after encoding)."""
    return list(pipeline.named_steps["prep"].get_feature_names_out())


def shap_values(pipeline: Pipeline, X: pd.DataFrame) -> tuple[np.ndarray, float, pd.DataFrame]:
    """SHAP values for the positive (churn) class, on the transformed features.

    Handles both older SHAP versions (a list per class) and newer ones (a 3-D array),
    and returns the base value in log-odds for the churn class.
    Returns (values[n, f], base_value, transformed_X_frame).
    """
    prep = pipeline.named_steps["prep"]
    clf = pipeline.named_steps["clf"]
    names = transformed_feature_names(pipeline)
    Xt = pd.DataFrame(prep.transform(X), columns=names, index=X.index)

    explainer = shap.TreeExplainer(clf)
    with warnings.catch_warnings():
        # SHAP announces its output format change for LightGBM; both formats are handled below.
        warnings.filterwarnings("ignore", message=".*shap values output has changed.*")
        raw = explainer.shap_values(Xt)
    if isinstance(raw, list):  # older SHAP: one array per class
        values = np.asarray(raw[1])
    else:
        values = np.asarray(raw)
        if values.ndim == 3:  # newer SHAP: (n, features, classes)
            values = values[:, :, 1]
    base = explainer.expected_value
    base = float(np.asarray(base).ravel()[-1])
    return values, base, Xt


def global_importance(pipeline: Pipeline, X: pd.DataFrame, max_samples: int = 1000,
                      seed: int = 42) -> pd.DataFrame:
    """Mean absolute SHAP value per feature, sorted, with the direction of its effect."""
    sample = X.sample(n=min(max_samples, len(X)), random_state=seed) if len(X) > max_samples else X
    values, _, Xt = shap_values(pipeline, sample)
    mean_abs = np.abs(values).mean(axis=0)
    # Direction: correlation between feature value and SHAP value (positive = pushes towards churn).
    direction = []
    for j in range(values.shape[1]):
        col = Xt.iloc[:, j].to_numpy(dtype=float)
        if np.std(col) == 0 or np.std(values[:, j]) == 0:
            direction.append(0.0)
        else:
            direction.append(float(np.corrcoef(col, values[:, j])[0, 1]))
    out = pd.DataFrame(
        {"feature": Xt.columns, "mean_abs_shap": mean_abs, "direction_corr": direction}
    )
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def explain_customer(pipeline: Pipeline, X_row: pd.DataFrame, top_k: int = 5) -> pd.DataFrame:
    """Top contributions for one customer (one row). Positive values raise churn risk."""
    if len(X_row) != 1:
        raise ValueError("explain_customer expects exactly one row.")
    values, _, Xt = shap_values(pipeline, X_row)
    contrib = pd.DataFrame(
        {"feature": Xt.columns, "value": Xt.iloc[0].to_numpy(), "shap": values[0]}
    )
    contrib["abs"] = contrib["shap"].abs()
    contrib = contrib.sort_values("abs", ascending=False).head(top_k)
    contrib["effect"] = np.where(contrib["shap"] > 0, "raises churn risk", "lowers churn risk")
    return contrib.drop(columns="abs").reset_index(drop=True)


def permutation_importance_table(pipeline: Pipeline, X: pd.DataFrame, y, seed: int = 42,
                                 n_repeats: int = 10) -> pd.DataFrame:
    """Drop in PR-AUC when each raw feature is shuffled. Computed on raw features, so it
    is not confused by one-hot columns."""
    result = permutation_importance(
        pipeline, X, y, scoring="average_precision", n_repeats=n_repeats,
        random_state=seed, n_jobs=1,
    )
    out = pd.DataFrame(
        {
            "feature": X.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    )
    return out.sort_values("importance_mean", ascending=False).reset_index(drop=True)
