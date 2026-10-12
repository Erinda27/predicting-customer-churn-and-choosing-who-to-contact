"""Loading, schema validation and cleaning.

Cleaning is deterministic and pure: every function returns new objects and never
mutates its input. Every change is written to a cleaning log so nothing is dropped
or altered silently.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from churn import config


class DataFileMissingError(FileNotFoundError):
    """Raised when the expected raw dataset is not on disk."""


def load_raw(path: str | Path | None = None) -> pd.DataFrame:
    """Read the raw churn CSV, raising a helpful error if it is missing."""
    path = Path(path) if path is not None else config.RAW_DATA_PATH
    if not path.exists():
        raise DataFileMissingError(
            f"Dataset not found at '{path}'.\n"
            "Download the 'Bank Customer Churn' dataset from Kaggle and save it as "
            f"'{config.RAW_DATA_PATH}', or use the Kaggle CLI (see README). "
            "To run without real data, train on synthetic demo data with: "
            "python -m churn.train --synthetic"
        )
    return pd.read_csv(path)


def validate_schema(df: pd.DataFrame) -> None:
    """Raise a ValueError listing any required columns that are absent."""
    missing = [c for c in config.REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input is missing required columns: {missing}")


def _log(log: list[dict], step: str, column: str, rows: int, action: str, reason: str) -> None:
    log.append(
        {"step": step, "column": column, "rows_affected": int(rows), "action": action, "reason": reason}
    )


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Clean the raw churn table.

    Returns the cleaned frame and a cleaning log. Rows are only removed for two
    logged reasons: duplicated CustomerId, and a missing or non-binary target.
    All other problems become NaN and are handled by imputation in the pipeline.
    """
    validate_schema(df)
    log: list[dict] = []
    work = df.copy()
    n_in = len(work)
    dropped = 0

    # 1. Duplicate customer identifiers: keep the first occurrence.
    dup_ids = work.duplicated(subset="CustomerId", keep="first")
    n_dup = int(dup_ids.sum())
    work = work.loc[~dup_ids]
    dropped += n_dup
    _log(log, "duplicate_customer_id", "CustomerId", n_dup,
         "dropped later occurrences" if n_dup else "none found",
         "CustomerId is the true unique key; a repeated ID is a duplicate record")

    # 2. Full-feature duplicates are reported but kept: identical feature values can
    #    occur legitimately (for example two customers with the same age and salary).
    feature_cols = list(config.FEATURES)
    n_feat_dup = int(work.duplicated(subset=feature_cols).sum())
    _log(log, "duplicate_feature_rows", "all features", n_feat_dup,
         "kept (reported only)",
         "identical feature values can be legitimate; CustomerId, not features, identifies a record")

    # 3. Drop identifier columns so they cannot leak into the model.
    work = work.drop(columns=list(config.ID_COLUMNS))
    _log(log, "drop_identifiers", ", ".join(config.ID_COLUMNS), len(work),
         "column removed", "identifiers carry no generalisable signal and can cause leakage")

    # 4. Target must be present and binary. These are the only other row drops.
    target = pd.to_numeric(work[config.TARGET], errors="coerce")
    bad_target = ~target.isin([0, 1])
    n_bad_target = int(bad_target.sum())
    work = work.loc[~bad_target.to_numpy()].copy()
    work[config.TARGET] = target.loc[work.index].astype(int)
    dropped += n_bad_target
    _log(log, "target_validity", config.TARGET, n_bad_target,
         "dropped rows" if n_bad_target else "none found",
         "a row without a valid 0/1 label cannot be used for training or evaluation")

    # 5. Numeric features: coerce to numbers, then flag implausible values as NaN.
    for col in config.NUMERIC_FEATURES:
        raw = work[col]
        coerced = pd.to_numeric(raw, errors="coerce")
        n_coerce = int((coerced.isna() & raw.notna()).sum())
        if n_coerce:
            _log(log, "numeric_coercion", col, n_coerce, "set to NaN",
                 "non-numeric text cannot be used as a number")
        low, high = config.VALID_RANGES[col]
        out_of_range = pd.Series(False, index=work.index)
        if low is not None:
            out_of_range |= coerced < low
        if high is not None:
            out_of_range |= coerced > high
        n_range = int(out_of_range.sum())
        coerced = coerced.mask(out_of_range)
        work[col] = coerced
        if n_range:
            _log(log, "range_check", col, n_range, "set to NaN (imputed later)",
                 f"value outside plausible range {low}-{high}")

    # 6. Zero balances are legitimate (many customers hold no deposit). They are
    #    logged for awareness but not changed.
    n_zero_balance = int((work["Balance"] == 0).sum())
    _log(log, "zero_balance_note", "Balance", n_zero_balance, "kept",
         "a zero balance is a real state (no deposit), not a recording error")

    # 7. Categorical features: normalise text, mark unexpected labels as 'Unknown'.
    for col, allowed in config.VALID_CATEGORIES.items():
        normalised = work[col].astype(object).where(work[col].notna(), None)
        normalised = normalised.map(lambda v: v.strip().title() if isinstance(v, str) else v)
        unexpected = normalised.notna() & ~normalised.isin(allowed)
        n_unexpected = int(unexpected.sum())
        normalised = normalised.mask(unexpected, "Unknown")
        work[col] = normalised
        if n_unexpected:
            _log(log, "unexpected_category", col, n_unexpected, "set to 'Unknown'",
                 f"label not in {allowed}")

    # 8. Binary flags: coerce to 0/1, anything else becomes NaN.
    for col in config.BINARY_FEATURES:
        coerced = pd.to_numeric(work[col], errors="coerce")
        invalid = coerced.notna() & ~coerced.isin([0, 1])
        n_invalid = int(invalid.sum())
        work[col] = coerced.mask(invalid)
        if n_invalid:
            _log(log, "binary_check", col, n_invalid, "set to NaN", "expected 0 or 1")

    # 9. Missing values are reported, not dropped.
    n_missing = int(work[list(config.FEATURES)].isna().sum().sum())
    _log(log, "missing_values", "features", n_missing, "kept (imputed in pipeline)",
         "imputation is fitted on training data only, to avoid leakage")

    out = work.reset_index(drop=True)
    # Guarantee: every row is either kept or accounted for in a logged drop.
    assert len(out) + dropped == n_in, "row accounting failed during cleaning"
    return out, pd.DataFrame(log)


def class_balance(df: pd.DataFrame) -> dict[str, float]:
    """Return counts and churn rate for the target."""
    y = df[config.TARGET]
    return {"n": int(len(y)), "churned": int(y.sum()), "churn_rate": float(y.mean())}


def missing_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missing counts and percentages."""
    counts = df.isna().sum()
    return pd.DataFrame({"missing": counts, "pct": (counts / len(df) * 100).round(2)}).query("missing > 0")


def resolve_data_source(allow_synthetic: bool = True) -> tuple[Path, bool]:
    """Return (path, is_synthetic). Uses the real file when present, else synthetic data."""
    if config.RAW_DATA_PATH.exists():
        return config.RAW_DATA_PATH, False
    if not allow_synthetic:
        raise DataFileMissingError(
            f"Raw dataset missing at '{config.RAW_DATA_PATH}' and synthetic fallback disabled."
        )
    if not config.SYNTHETIC_DATA_PATH.exists():
        from churn.make_synthetic import write_synthetic

        write_synthetic(config.SYNTHETIC_DATA_PATH)
    return config.SYNTHETIC_DATA_PATH, True
