"""Classification metrics, error analysis and plots.

Accuracy is reported only as a secondary figure. On a ~20% churn rate, a model that
never flags anyone already scores ~80%, so it is misleading as a headline number.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def _as_arrays(y_true, proba) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(proba, dtype=float)
    if y.shape[0] != p.shape[0]:
        raise ValueError("y_true and proba must have the same length.")
    return y, p


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    """Precision, recall, F1, ROC-AUC, PR-AUC, Brier score and (secondary) accuracy.

    ROC-AUC and PR-AUC are NaN when only one class is present, because they are
    undefined in that case.
    """
    y, p = _as_arrays(y_true, proba)
    pred = (p >= threshold).astype(int)
    single_class = len(np.unique(y)) < 2
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": np.nan if single_class else float(roc_auc_score(y, p)),
        "pr_auc": np.nan if single_class else float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)) if len(y) else np.nan,
        "accuracy_secondary": float(accuracy_score(y, pred)) if len(y) else np.nan,
    }


def majority_class_baseline(y_true, threshold: float = 0.5) -> dict[str, float]:
    """A naive model that predicts the training prevalence for everyone.

    It shows why accuracy misleads: it scores high accuracy while identifying no churners.
    """
    y = np.asarray(y_true).astype(int)
    prevalence = float(y.mean()) if len(y) else 0.0
    proba = np.full(len(y), prevalence)
    return classification_metrics(y, proba, threshold)


def segment_performance(
    frame: pd.DataFrame, group_col: str, y_col: str = "y", pred_col: str = "pred"
) -> pd.DataFrame:
    """Error profile by segment: sample size, churn rate, recall, precision, FPR and FNR."""
    rows = []
    for group, sub in frame.groupby(group_col, observed=True):
        y = sub[y_col].to_numpy()
        pred = sub[pred_col].to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                group_col: group,
                "n": int(len(sub)),
                "churn_rate": float(y.mean()) if len(y) else np.nan,
                "recall": tp / (tp + fn) if (tp + fn) else np.nan,
                "precision": tp / (tp + fp) if (tp + fp) else np.nan,
                "false_positive_rate": fp / (fp + tn) if (fp + tn) else np.nan,
                "false_negative_rate": fn / (fn + tp) if (fn + tp) else np.nan,
                "false_positives": int(fp),
                "false_negatives": int(fn),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- plots

def _save(fig, path: Path | None) -> None:
    if path is not None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")


def plot_roc_pr(y_true, probas: dict[str, np.ndarray], path: Path | None = None):
    """Side-by-side ROC and precision-recall curves for several models."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    for name, p in probas.items():
        RocCurveDisplay.from_predictions(y_true, p, name=name, ax=ax1)
        PrecisionRecallDisplay.from_predictions(y_true, p, name=name, ax=ax2)
    prevalence = float(np.mean(y_true))
    ax2.axhline(prevalence, ls="--", color="grey", label=f"no-skill ({prevalence:.2f})")
    ax1.plot([0, 1], [0, 1], ls=":", color="grey")
    ax1.set_title("ROC curve (validation)")
    ax2.set_title("Precision-recall curve (validation)")
    ax2.legend(loc="upper right")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_confusion(y_true, proba, threshold: float, title: str, path: Path | None = None):
    """Confusion matrix at a given decision threshold."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    fig, ax = plt.subplots(figsize=(4.8, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_true, pred, display_labels=["Stayed", "Churned"], cmap="Blues", ax=ax, colorbar=False
    )
    ax.set_title(f"{title}\n(threshold = {threshold:.3f})")
    fig.tight_layout()
    _save(fig, path)
    return fig


def plot_calibration(y_true, probas: dict[str, np.ndarray], path: Path | None = None, bins: int = 10):
    """Reliability diagram. A well-calibrated model lies near the diagonal."""
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color="grey", label="perfectly calibrated")
    for name, p in probas.items():
        frac_pos, mean_pred = calibration_curve(y_true, p, n_bins=bins, strategy="quantile")
        ax.plot(mean_pred, frac_pos, marker="o", label=name)
    ax.set_xlabel("Predicted probability of churn")
    ax.set_ylabel("Observed churn rate")
    ax.set_title("Calibration plot (validation)")
    ax.legend()
    fig.tight_layout()
    _save(fig, path)
    return fig


def _label(value) -> str:
    """Print whole-number floats (e.g. product counts after cleaning) without '.0'."""
    return str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)


def describe_segment_errors(segments: dict[str, pd.DataFrame], min_n: int = 30) -> list[str]:
    """Plain-language findings from segment error tables, derived from the numbers.

    For each segmentation, names the group whose churners are missed most often (false
    negative rate) and the group most often flagged unnecessarily (false positive rate).
    Groups smaller than ``min_n`` are skipped because their rates are too noisy to read.
    """
    findings: list[str] = []
    for name, seg in segments.items():
        key = seg.columns[0]
        big = seg[seg["n"] >= min_n]
        if big.empty:
            continue
        for col, verb in [("false_negative_rate", "misses churners most often"),
                          ("false_positive_rate", "flags non-churners most often")]:
            rates = big.dropna(subset=[col])
            if len(rates) < 2:
                continue
            worst, best = rates.loc[rates[col].idxmax()], rates.loc[rates[col].idxmin()]
            findings.append(
                f"{name}: '{_label(worst[key])}' {verb} ({worst[col]:.0%}, n={int(worst['n'])}, "
                f"churn rate {worst['churn_rate']:.0%}) vs '{_label(best[key])}' ({best[col]:.0%})."
            )
    return findings
