"""Metric and error-analysis helpers."""

import numpy as np
import pandas as pd

from churn import evaluate


def test_majority_baseline_has_high_accuracy_but_no_recall():
    y = np.array([0] * 80 + [1] * 20)
    m = evaluate.majority_class_baseline(y)
    assert m["accuracy_secondary"] == 0.8
    assert m["recall"] == 0.0


def test_metrics_are_bounded_and_correct_on_perfect_model():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.2, 0.8, 0.9])
    m = evaluate.classification_metrics(y, p, threshold=0.5)
    assert m["precision"] == 1.0 and m["recall"] == 1.0
    assert m["roc_auc"] == 1.0
    assert 0 <= m["brier"] <= 1


def test_segment_performance_counts_add_up():
    frame = pd.DataFrame({"g": ["a", "a", "b", "b"], "y": [1, 0, 1, 0], "pred": [1, 1, 0, 0]})
    seg = evaluate.segment_performance(frame, "g")
    assert seg["n"].sum() == 4
    row_a = seg.set_index("g").loc["a"]
    assert row_a["false_positives"] == 1
    assert row_a["recall"] == 1.0


def test_describe_segment_errors_names_the_worst_group():
    frame = pd.DataFrame({
        "g": ["a"] * 40 + ["b"] * 40,
        "y": [1] * 20 + [0] * 20 + [1] * 20 + [0] * 20,
        "pred": [1] * 20 + [0] * 20 + [0] * 20 + [1] * 20,  # b misses every churner
    })
    lines = evaluate.describe_segment_errors({"g": evaluate.segment_performance(frame, "g")})
    assert any("'b' misses churners most often (100%" in line for line in lines)


def test_describe_segment_errors_skips_tiny_groups():
    frame = pd.DataFrame({"g": ["a"] * 5 + ["b"] * 5, "y": [1, 0] * 5, "pred": [0, 1] * 5})
    assert evaluate.describe_segment_errors({"g": evaluate.segment_performance(frame, "g")}) == []
