"""Shared fixtures. All tests use synthetic data so they never need the real dataset."""

import pytest

from churn import make_synthetic


@pytest.fixture(scope="session")
def synthetic_raw():
    """A small synthetic table with the same schema as the Kaggle data."""
    return make_synthetic.generate(n=1500, seed=123)
