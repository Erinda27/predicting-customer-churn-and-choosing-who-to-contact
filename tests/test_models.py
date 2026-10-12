"""Model fitting, probability validity, reproducibility and persistence."""

import numpy as np
import pytest

from churn import config, data, features, models
from churn.evaluate import classification_metrics


@pytest.fixture(scope="module")
def splits(synthetic_raw):
    cleaned, _ = data.clean(synthetic_raw)
    return features.split_stratified(cleaned)


def test_baseline_outputs_valid_probabilities(splits):
    m = models.build_baseline().fit(splits.X_train, splits.y_train)
    proba = m.predict_proba(splits.X_val)
    assert proba.shape == (len(splits.X_val), 2)
    p = models.predict_churn_proba(m, splits.X_val)
    assert np.all((p >= 0) & (p <= 1))
    assert np.allclose(proba.sum(axis=1), 1.0)


def test_boosted_outputs_valid_probabilities(splits):
    m = models.build_boosted(n_estimators=50, learning_rate=0.1, num_leaves=7,
                             class_weight="balanced") if models.BOOSTER_BACKEND == "lightgbm" else \
        models.build_boosted(max_iter=50, learning_rate=0.1, max_leaf_nodes=7, class_weight="balanced")
    m.fit(splits.X_train, splits.y_train)
    p = models.predict_churn_proba(m, splits.X_val)
    assert p.shape == (len(splits.X_val),)
    assert np.all((p >= 0) & (p <= 1))


def test_predict_rejects_out_of_range_probabilities():
    class Broken:
        def predict_proba(self, X):
            return np.column_stack([np.zeros(len(X)), np.full(len(X), 1.5)])

    with pytest.raises(ValueError, match="outside"):
        models.predict_churn_proba(Broken(), np.zeros((4, 2)))


def test_saved_model_loads_with_identical_predictions(splits, tmp_path):
    m = models.build_baseline().fit(splits.X_train, splits.y_train)
    bundle = {"model": m, "threshold": 0.33, "features": list(config.FEATURES)}
    path = models.save_bundle(bundle, tmp_path / "bundle.joblib")
    loaded = models.load_bundle(path)
    assert loaded["threshold"] == 0.33
    np.testing.assert_allclose(
        models.predict_churn_proba(m, splits.X_val),
        models.predict_churn_proba(loaded["model"], splits.X_val),
    )


def test_training_is_reproducible_with_fixed_seed(splits):
    kwargs = dict(n_estimators=40, learning_rate=0.1, num_leaves=7, class_weight="balanced") \
        if models.BOOSTER_BACKEND == "lightgbm" else \
        dict(max_iter=40, learning_rate=0.1, max_leaf_nodes=7, class_weight="balanced")
    a = models.build_boosted(**kwargs).fit(splits.X_train, splits.y_train)
    b = models.build_boosted(**kwargs).fit(splits.X_train, splits.y_train)
    np.testing.assert_allclose(
        models.predict_churn_proba(a, splits.X_val),
        models.predict_churn_proba(b, splits.X_val),
    )


def test_missing_bundle_gives_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python -m churn.train"):
        models.load_bundle(tmp_path / "missing.joblib")


def test_baseline_ignores_gender_when_asked(splits):
    no_gender = tuple(f for f in config.FEATURES if f != "Gender")
    m = models.build_baseline(features=no_gender).fit(splits.X_train[list(no_gender)], splits.y_train)
    names = m.named_steps["prep"].get_feature_names_out()
    assert not any(n.startswith("Gender") for n in names)


def test_classification_metrics_single_class_is_nan_not_error():
    m = classification_metrics([0, 0, 0, 0], [0.1, 0.2, 0.3, 0.4])
    assert np.isnan(m["roc_auc"]) and np.isnan(m["pr_auc"])


def _small_boosted():
    if models.BOOSTER_BACKEND == "lightgbm":
        return models.build_boosted(n_estimators=30, learning_rate=0.1, num_leaves=7)
    return models.build_boosted(max_iter=30, learning_rate=0.1, max_leaf_nodes=7)


def test_shap_values_have_one_column_per_transformed_feature(splits):
    """SHAP returns a list, a 2-D or a 3-D array depending on version; the wrapper must
    always give (rows, features) for the churn class."""
    from churn import explain

    m = _small_boosted().fit(splits.X_train, splits.y_train)
    values, base, Xt = explain.shap_values(m, splits.X_val.head(25))
    assert values.shape == (25, Xt.shape[1])
    assert np.isfinite(base)
    top = explain.explain_customer(m, splits.X_val.head(1), top_k=4)
    assert len(top) == 4 and set(top["effect"]) <= {"raises churn risk", "lowers churn risk"}


def test_prediction_on_single_class_batch_works(splits):
    m = _small_boosted().fit(splits.X_train, splits.y_train)
    stayers = splits.X_val[splits.y_val.to_numpy() == 0].head(10)
    p = models.predict_churn_proba(m, stayers)
    assert p.shape == (10,) and np.all((p >= 0) & (p <= 1))
