"""Splitting, leakage safeguards and preprocessing behaviour."""

import numpy as np
import pandas as pd
import pytest

from churn import config, data, features


@pytest.fixture
def cleaned(synthetic_raw):
    out, _ = data.clean(synthetic_raw)
    return out


def test_split_sizes_are_roughly_60_20_20(cleaned):
    s = features.split_stratified(cleaned)
    n = len(cleaned)
    assert len(s.y_train) / n == pytest.approx(0.6, abs=0.02)
    assert len(s.y_val) / n == pytest.approx(0.2, abs=0.02)
    assert len(s.y_test) / n == pytest.approx(0.2, abs=0.02)


def test_split_preserves_class_ratio(cleaned):
    s = features.split_stratified(cleaned)
    overall = cleaned[config.TARGET].mean()
    for y in (s.y_train, s.y_val, s.y_test):
        assert y.mean() == pytest.approx(overall, abs=0.02)


def test_no_row_overlap_between_splits(cleaned):
    s = features.split_stratified(cleaned)
    train, val, test = set(s.X_train.index), set(s.X_val.index), set(s.X_test.index)
    assert not (train & val) and not (train & test) and not (val & test)
    assert len(train | val | test) == len(cleaned)


def test_split_is_reproducible(cleaned):
    a = features.split_stratified(cleaned)
    b = features.split_stratified(cleaned)
    pd.testing.assert_index_equal(a.X_test.index, b.X_test.index)


def test_split_rejects_tiny_class(cleaned):
    tiny = cleaned.copy()
    tiny[config.TARGET] = 0
    tiny.loc[tiny.index[:2], config.TARGET] = 1
    with pytest.raises(ValueError, match="Too few examples"):
        features.split_stratified(tiny)


def test_scaler_is_fitted_on_training_data_only(cleaned):
    """Shift the validation set so its mean differs from training. If the scaler had
    seen validation data, its mean would drift towards the full-data mean."""
    s = features.split_stratified(cleaned)
    X_val_shifted = s.X_val.copy()
    X_val_shifted["Age"] = X_val_shifted["Age"] + 40  # large artificial shift
    prep = features.build_preprocessor()
    prep.fit(s.X_train)
    scaler = prep.named_transformers_["num"].named_steps["scale"]
    age_idx = list(config.NUMERIC_FEATURES).index("Age")
    assert scaler.mean_[age_idx] == pytest.approx(s.X_train["Age"].mean(), rel=1e-6)
    full_mean = pd.concat([s.X_train, X_val_shifted])["Age"].mean()
    assert abs(scaler.mean_[age_idx] - full_mean) > 1.0


def test_imputation_statistics_come_from_training(cleaned):
    s = features.split_stratified(cleaned)
    Xtr = s.X_train.copy()
    Xtr.loc[Xtr.index[:50], "Balance"] = np.nan
    prep = features.build_preprocessor().fit(Xtr)
    imputer = prep.named_transformers_["num"].named_steps["impute"]
    bal_idx = list(config.NUMERIC_FEATURES).index("Balance")
    assert imputer.statistics_[bal_idx] == pytest.approx(Xtr["Balance"].median())


def test_unseen_category_at_prediction_does_not_crash(cleaned):
    s = features.split_stratified(cleaned)
    prep = features.build_preprocessor().fit(s.X_train)
    novel = s.X_val.head(3).copy()
    novel["Geography"] = "Atlantis"
    out = prep.transform(novel)
    assert out.shape[0] == 3
    assert np.isfinite(out).all()


def test_missing_feature_values_at_prediction_are_imputed(cleaned):
    s = features.split_stratified(cleaned)
    prep = features.build_preprocessor().fit(s.X_train)
    with_nan = s.X_val.head(4).copy()
    with_nan.iloc[0, 0] = np.nan
    assert np.isfinite(prep.transform(with_nan)).all()


def test_preprocessor_output_has_expected_width(cleaned):
    s = features.split_stratified(cleaned)
    prep = features.build_preprocessor().fit(s.X_train)
    n_cats = sum(s.X_train[c].nunique() for c in config.CATEGORICAL_FEATURES)
    expected = len(config.NUMERIC_FEATURES) + n_cats + len(config.BINARY_FEATURES)
    assert prep.transform(s.X_train.head(5)).shape[1] == expected
