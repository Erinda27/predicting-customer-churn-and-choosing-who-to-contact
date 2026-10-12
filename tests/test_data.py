"""Data loading, schema validation and cleaning."""

import numpy as np
import pandas as pd
import pytest

from churn import config, data


def test_identifier_columns_are_dropped(synthetic_raw):
    cleaned, _ = data.clean(synthetic_raw)
    for col in config.ID_COLUMNS:
        assert col not in cleaned.columns


def test_missing_required_column_raises_clear_error(synthetic_raw):
    with pytest.raises(ValueError, match="missing required columns"):
        data.clean(synthetic_raw.drop(columns=["Age"]))


def test_no_rows_silently_lost(synthetic_raw):
    dirty = pd.concat([synthetic_raw, synthetic_raw.iloc[:5]], ignore_index=True)  # 5 duplicate IDs
    dirty.loc[0, "Exited"] = np.nan  # one invalid target
    cleaned, log = data.clean(dirty)
    dropped = log.loc[log["step"].isin(["duplicate_customer_id", "target_validity"]), "rows_affected"].sum()
    assert len(cleaned) + dropped == len(dirty)
    assert len(cleaned) == len(dirty) - 6


def test_target_is_binary_integer(synthetic_raw):
    cleaned, _ = data.clean(synthetic_raw)
    assert set(cleaned[config.TARGET].unique()) <= {0, 1}
    assert cleaned[config.TARGET].dtype.kind == "i"


def test_implausible_values_become_nan_not_dropped(synthetic_raw):
    raw = synthetic_raw.copy()
    raw.loc[0, "Age"] = 250
    raw.loc[1, "Balance"] = -40.0
    raw.loc[2, "CreditScore"] = 9000
    before = len(raw)
    cleaned, log = data.clean(raw)
    assert len(cleaned) == before
    assert pd.isna(cleaned.loc[0, "Age"])
    assert pd.isna(cleaned.loc[1, "Balance"])
    assert pd.isna(cleaned.loc[2, "CreditScore"])
    assert "range_check" in set(log["step"])


def test_unexpected_category_becomes_unknown(synthetic_raw):
    raw = synthetic_raw.copy()
    raw.loc[0, "Geography"] = "  mars "
    raw.loc[1, "Gender"] = "Other"
    cleaned, log = data.clean(raw)
    assert cleaned.loc[0, "Geography"] == "Unknown"
    assert cleaned.loc[1, "Gender"] == "Unknown"
    assert "unexpected_category" in set(log["step"])


def test_category_whitespace_and_case_normalised(synthetic_raw):
    raw = synthetic_raw.copy()
    raw.loc[0, "Geography"] = "  germany "
    cleaned, _ = data.clean(raw)
    assert cleaned.loc[0, "Geography"] == "Germany"


def test_zero_balance_is_kept_and_logged(synthetic_raw):
    raw = synthetic_raw.copy()
    raw.loc[0, "Balance"] = 0.0
    cleaned, log = data.clean(raw)
    assert cleaned.loc[0, "Balance"] == 0.0
    assert "zero_balance_note" in set(log["step"])


def test_clean_does_not_mutate_input(synthetic_raw):
    original = synthetic_raw.copy(deep=True)
    data.clean(synthetic_raw)
    pd.testing.assert_frame_equal(synthetic_raw, original)


def test_cleaning_is_deterministic(synthetic_raw):
    a, log_a = data.clean(synthetic_raw)
    b, log_b = data.clean(synthetic_raw)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(log_a, log_b)


def test_load_raw_missing_file_gives_helpful_error(tmp_path):
    with pytest.raises(data.DataFileMissingError, match="--synthetic"):
        data.load_raw(tmp_path / "does_not_exist.csv")


def test_load_raw_reads_csv(tmp_path, synthetic_raw):
    path = tmp_path / "churn.csv"
    synthetic_raw.to_csv(path, index=False)
    loaded = data.load_raw(path)
    assert loaded.shape == synthetic_raw.shape


def test_class_balance_reports_rate(synthetic_raw):
    cleaned, _ = data.clean(synthetic_raw)
    stats = data.class_balance(cleaned)
    assert stats["n"] == len(cleaned)
    assert stats["churn_rate"] == pytest.approx(cleaned[config.TARGET].mean())
