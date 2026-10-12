"""Smoke tests for the Streamlit app, run headlessly with Streamlit's AppTest."""

from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from churn import config

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def _fresh_cache():
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()


def test_app_explains_how_to_train_when_model_is_missing(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "MODEL_BUNDLE_PATH", tmp_path / "missing.joblib")
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    assert any("python -m churn.train" in e.value for e in at.error)


@pytest.mark.skipif(not config.MODEL_BUNDLE_PATH.exists(), reason="no trained model bundle")
def test_app_scores_a_customer_and_recommends_an_action():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert "Churn probability" in labels and "Decision threshold" in labels
    messages = [m.value for m in at.success] + [m.value for m in at.info]
    assert any("Recommended action" in m for m in messages)


@pytest.mark.skipif(not config.MODEL_BUNDLE_PATH.exists(), reason="no trained model bundle")
def test_app_moves_threshold_when_offer_cost_changes():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.slider[0].set_value(100.0).run()
    threshold = next(m.value for m in at.metric if m.label == "Decision threshold")
    assert threshold == "0.667"  # break-even = 100 / (0.30 * 500)
