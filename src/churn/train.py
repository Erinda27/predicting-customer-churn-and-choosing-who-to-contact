"""End-to-end training: clean, split, baseline, tune, calibrate, choose threshold, test once.

Run from the command line:
    python -m churn.train            # uses data/raw/Churn_Modelling.csv (raises if missing)
    python -m churn.train --synthetic  # uses generated demo data (NOT real data)

The same function ``train_pipeline`` is used by the notebook, so results agree.
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from churn import business, config, data, evaluate, explain, features, models
from churn.config import BusinessAssumptions


@dataclass
class TrainingResult:
    """Everything produced by one training run. Nothing here is re-fitted later."""

    source_name: str
    is_synthetic: bool
    raw_rows: int
    cleaned: pd.DataFrame
    cleaning_log: pd.DataFrame
    splits: features.Splits
    baseline: Any
    search: Any
    boosted_uncalibrated: Any
    calibrated: Any
    final_model: Any
    final_is_calibrated: bool
    brier_uncalibrated: float
    brier_calibrated: float
    assumptions: BusinessAssumptions
    threshold: float
    sweep_val: pd.DataFrame
    val_probas: dict[str, np.ndarray]
    test_proba: np.ndarray
    metrics_val: pd.DataFrame
    metrics_test: dict[str, float]
    metrics_test_default: dict[str, float]
    strategy_test: pd.DataFrame
    sensitivity: pd.DataFrame
    global_importance: pd.DataFrame
    permutation_importance: pd.DataFrame
    segments: dict[str, pd.DataFrame]
    gender_free: dict[str, float]
    example_customers: pd.DataFrame
    example_explanations: dict[str, pd.DataFrame] = field(default_factory=dict)
    bundle: dict[str, Any] = field(default_factory=dict)


def _versions() -> dict[str, str]:
    out = {"python": platform.python_version()}
    for pkg in ["pandas", "numpy", "scikit-learn", "lightgbm", "shap", "joblib"]:
        try:
            out[pkg] = version(pkg)
        except PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def _predict(model: Any, X: pd.DataFrame) -> np.ndarray:
    return models.predict_churn_proba(model, X)


def train_pipeline(
    raw: pd.DataFrame,
    *,
    source_name: str,
    is_synthetic: bool,
    assumptions: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS,
    n_iter: int = config.SEARCH_ITERATIONS,
) -> TrainingResult:
    """Run the full workflow. The test set is scored exactly once, after all choices are made."""
    a = assumptions

    # 1. Clean and log every change.
    cleaned, cleaning_log = data.clean(raw)

    # 2. Stratified 60/20/20 split before any fitting.
    splits = features.split_stratified(cleaned)
    Xtr, ytr, Xva, yva = splits.X_train, splits.y_train, splits.X_val, splits.y_val

    # 3. Baseline, trained on training data only.
    baseline = models.build_baseline().fit(Xtr, ytr)
    p_base_val = _predict(baseline, Xva)

    # 4. Boosted model, tuned by stratified CV on training data (PR-AUC).
    search = models.tune_boosted(Xtr, ytr, n_iter=n_iter)
    boosted = search.best_estimator_

    # 5. Calibration: fit on training data via internal CV, keep it only if it improves Brier on validation.
    calibrated = models.calibrate(boosted, Xtr, ytr)
    p_boost_uncal_val = _predict(boosted, Xva)
    p_boost_cal_val = _predict(calibrated, Xva)
    brier_uncal = float(evaluate.classification_metrics(yva, p_boost_uncal_val)["brier"])
    brier_cal = float(evaluate.classification_metrics(yva, p_boost_cal_val)["brier"])
    use_calibrated = brier_cal < brier_uncal
    final_model = calibrated if use_calibrated else boosted
    p_final_val = p_boost_cal_val if use_calibrated else p_boost_uncal_val

    # 6. Threshold chosen on validation by expected value.
    threshold = business.optimal_threshold(p_final_val, a)
    sweep_val = business.threshold_sweep(yva, p_final_val, a)

    # 7. Validation metrics for every model, with majority-class baseline for context.
    val_probas = {"Logistic regression": p_base_val, "Boosted (uncalibrated)": p_boost_uncal_val,
                  "Boosted (final)": p_final_val}
    rows = []
    for name, p in [("Majority-class baseline", np.full(len(yva), ytr.mean()))] + list(val_probas.items()):
        m = evaluate.classification_metrics(yva, p, threshold=0.5)
        m["model"] = name
        rows.append(m)
    metrics_val = pd.DataFrame(rows).set_index("model")

    # 8. Error analysis and the gender-free check, on validation only. Test stays untouched.
    val_frame = Xva.copy()
    val_frame["y"] = yva.to_numpy()
    val_frame["pred"] = (p_final_val >= threshold).astype(int)
    val_frame["age_band"] = pd.cut(val_frame["Age"], [17, 30, 40, 50, 60, 100],
                                   labels=["18-30", "31-40", "41-50", "51-60", "61+"])
    segments = {
        col: evaluate.segment_performance(val_frame, col)
        for col in ["Geography", "Gender", "age_band", "NumOfProducts"]
    }

    best_params = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
    no_gender = tuple(f for f in config.FEATURES if f != "Gender")
    # Calibrated the same way as the final model. Balanced class weights inflate raw
    # probabilities, so comparing an uncalibrated model's expected value would be unfair.
    gf_model = models.calibrate(models.build_boosted(no_gender, **best_params),
                                Xtr[list(no_gender)], ytr)
    p_gf_val = _predict(gf_model, Xva[list(no_gender)])
    gf_threshold = business.optimal_threshold(p_gf_val, a)
    gender_free = {
        "pr_auc_with_gender": float(metrics_val.loc["Boosted (final)", "pr_auc"]),
        "pr_auc_without_gender": float(evaluate.classification_metrics(yva, p_gf_val)["pr_auc"]),
        "expected_value_with_gender": business.total_expected_value(p_final_val, threshold, a),
        "threshold_with_gender": threshold,
        "expected_value_without_gender": business.total_expected_value(p_gf_val, gf_threshold, a),
        "threshold_without_gender": gf_threshold,
    }

    # 9. Explanations on the uncalibrated boosted model (ranking identical, SHAP-compatible).
    global_imp = explain.global_importance(boosted, Xva)
    perm_imp = explain.permutation_importance_table(boosted, Xva, yva)
    order = np.argsort(-p_final_val)
    example_idx = {
        "highest_risk": order[0],
        "borderline": order[np.argmin(np.abs(p_final_val - threshold))],
        "lowest_risk": order[-1],
    }
    example_customers = Xva.iloc[list(example_idx.values())].copy()
    example_customers.insert(0, "churn_probability", p_final_val[list(example_idx.values())])
    example_customers.index = list(example_idx.keys())
    example_expl = {k: explain.explain_customer(boosted, Xva.iloc[[i]]) for k, i in example_idx.items()}

    # 10. Test set, touched once. Report the chosen threshold and the default 0.5.
    p_test = _predict(final_model, splits.X_test)
    yte = splits.y_test
    metrics_test = evaluate.classification_metrics(yte, p_test, threshold)
    metrics_test_default = evaluate.classification_metrics(yte, p_test, config.DEFAULT_THRESHOLD)
    strategy_test = business.strategy_comparison(yte, p_test, threshold, a)
    sensitivity = business.sensitivity_grid(yva, p_final_val, a)

    # 11. Bundle for the app. Final test metrics are stored as a record, not used to tune anything.
    bundle = {
        "model": final_model,
        "explain_model": boosted,
        "threshold": threshold,
        "features": list(config.FEATURES),
        "assumptions": asdict(a),
        "metadata": {
            "trained_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "seed": config.RANDOM_SEED,
            "data_source": source_name,
            "is_synthetic": is_synthetic,
            "n_rows_cleaned": int(len(cleaned)),
            "churn_rate": float(cleaned[config.TARGET].mean()),
            "booster": models.BOOSTER_BACKEND,
            "best_params": best_params,
            "calibrated": bool(use_calibrated),
            "brier_uncalibrated_val": brier_uncal,
            "brier_calibrated_val": brier_cal,
            "churn_definition": config.CHURN_DEFINITION,
            "currency": a.currency,
            "versions": _versions(),
            "test_metrics_at_threshold": metrics_test,
        },
    }

    return TrainingResult(
        source_name=source_name, is_synthetic=is_synthetic, raw_rows=len(raw), cleaned=cleaned,
        cleaning_log=cleaning_log, splits=splits, baseline=baseline, search=search,
        boosted_uncalibrated=boosted, calibrated=calibrated, final_model=final_model,
        final_is_calibrated=use_calibrated, brier_uncalibrated=brier_uncal,
        brier_calibrated=brier_cal, assumptions=a, threshold=threshold, sweep_val=sweep_val,
        val_probas=val_probas, test_proba=p_test, metrics_val=metrics_val,
        metrics_test=metrics_test, metrics_test_default=metrics_test_default,
        strategy_test=strategy_test, sensitivity=sensitivity, global_importance=global_imp,
        permutation_importance=perm_imp, segments=segments, gender_free=gender_free,
        example_customers=example_customers, example_explanations=example_expl, bundle=bundle,
    )


# ---------------------------------------------------------------- outputs

def write_outputs(res: TrainingResult, out_dir: Path = config.REPORTS_DIR,
                  model_path: Path = config.MODEL_BUNDLE_PATH) -> dict[str, Path]:
    """Write tables, figures, the results summary and the model bundle."""
    import matplotlib.pyplot as plt
    import shap

    fig_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    res.cleaning_log.to_csv(tables_dir / "cleaning_log.csv", index=False)
    res.metrics_val.to_csv(tables_dir / "metrics_validation.csv")
    res.sweep_val.to_csv(tables_dir / "threshold_sweep_validation.csv", index=False)
    res.strategy_test.to_csv(tables_dir / "strategy_comparison_test.csv", index=False)
    res.sensitivity.to_csv(tables_dir / "sensitivity_grid.csv", index=False)
    res.global_importance.to_csv(tables_dir / "shap_global_importance.csv", index=False)
    res.permutation_importance.to_csv(tables_dir / "permutation_importance.csv", index=False)
    res.example_customers.to_csv(tables_dir / "example_customers.csv")
    for name, seg in res.segments.items():
        seg.to_csv(tables_dir / f"segment_{name}.csv", index=False)
    pd.DataFrame(res.search.cv_results_).sort_values("rank_test_score").head(10).to_csv(
        tables_dir / "cv_top10.csv", index=False
    )

    # Figure 1: ROC and PR on validation.
    y_val = res.splits.y_val
    written["roc_pr"] = fig_dir / "roc_pr_validation.png"
    evaluate.plot_roc_pr(y_val, {"Logistic regression": res.val_probas["Logistic regression"],
                                 "Boosted (final)": res.val_probas["Boosted (final)"]}, written["roc_pr"])
    plt.close("all")

    # Figure 2: calibration.
    written["calibration"] = fig_dir / "calibration_validation.png"
    evaluate.plot_calibration(y_val, {
        "Boosted (uncalibrated)": res.val_probas["Boosted (uncalibrated)"],
        "Boosted (calibrated)": models.predict_churn_proba(res.calibrated, res.splits.X_val),
    }, written["calibration"])
    plt.close("all")

    # Figure 3: confusion matrix on the test set at the chosen threshold.
    written["confusion"] = fig_dir / "confusion_test.png"
    evaluate.plot_confusion(res.splits.y_test, res.test_proba, res.threshold,
                            "Boosted model, test set", written["confusion"])
    plt.close("all")

    # Figure 4: expected value versus threshold.
    written["threshold"] = fig_dir / "threshold_expected_value.png"
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(res.sweep_val["threshold"], res.sweep_val["expected_value"], label="Expected value (model)")
    ax.axvline(res.threshold, color="tab:green", ls="--", label=f"Optimal threshold {res.threshold:.3f}")
    ax.axvline(config.DEFAULT_THRESHOLD, color="tab:red", ls=":", label="Default 0.5")
    ax.axhline(0, color="grey", lw=0.8)
    ax.set_xlabel("Decision threshold (contact if churn probability >=)")
    ax.set_ylabel(f"Total expected net value ({res.assumptions.currency})")
    ax.set_title("Expected value by threshold (validation set)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(written["threshold"], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 5: sensitivity heatmaps at the base success rate.
    written["sensitivity"] = fig_dir / "sensitivity_heatmaps.png"
    base_rate = res.assumptions.success_rate
    sub = res.sensitivity[np.isclose(res.sensitivity["success_rate"], base_rate)]
    t_piv = sub.pivot(index="offer_cost", columns="customer_value", values="optimal_threshold")
    v_piv = sub.pivot(index="offer_cost", columns="customer_value", values="expected_value_model")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, piv, title, fmt, cmap in [
        (ax1, t_piv, "Optimal threshold ('none' = no offer pays back)", "{:.3f}", "viridis"),
        (ax2, v_piv, f"Total expected value ({res.assumptions.currency})", "{:,.0f}", "magma"),
    ]:
        im = ax.imshow(piv.values, cmap=cmap, aspect="auto")
        ax.set_xticks(range(piv.shape[1]), [f"{c:,.0f}" for c in piv.columns])
        ax.set_yticks(range(piv.shape[0]), [f"{r:,.0f}" for r in piv.index])
        ax.set_xlabel("Customer value saved (GBP)")
        ax.set_ylabel("Offer cost (GBP)")
        ax.set_title(f"{title}\n(success rate = {base_rate:.0%})")
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.values[i, j]
                label = "none" if (fmt.startswith("{:.3f}") and v >= 1.0) else fmt.format(v)
                ax.text(j, i, label, ha="center", va="center", color="black", fontsize=9,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(written["sensitivity"], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Figure 6: SHAP summary (beeswarm) on validation.
    written["shap"] = fig_dir / "shap_summary.png"
    values, _, Xt = explain.shap_values(res.boosted_uncalibrated, res.splits.X_val)
    shap.summary_plot(values, Xt, show=False, max_display=12)
    plt.title("SHAP summary: what the model relies on (validation)")
    plt.gcf().savefig(written["shap"], dpi=150, bbox_inches="tight")
    plt.close("all")

    # Figure 7: permutation importance.
    written["permutation"] = fig_dir / "permutation_importance.png"
    pi = res.permutation_importance.sort_values("importance_mean")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(pi["feature"], pi["importance_mean"], xerr=pi["importance_std"], color="tab:blue")
    ax.set_xlabel("Drop in PR-AUC when feature is shuffled")
    ax.set_title("Permutation importance (validation)")
    fig.tight_layout()
    fig.savefig(written["permutation"], dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Results summary used by README and memo, so every number there comes from this run.
    summary = {
        "data_source": res.source_name,
        "is_synthetic": res.is_synthetic,
        "raw_rows": res.raw_rows,
        "cleaned_rows": int(len(res.cleaned)),
        "churn_rate": float(res.cleaned[config.TARGET].mean()),
        "split_sizes": {"train": int(len(res.splits.y_train)), "val": int(len(res.splits.y_val)),
                        "test": int(len(res.splits.y_test))},
        "assumptions": asdict(res.assumptions),
        "best_params": res.bundle["metadata"]["best_params"],
        "cv_best_pr_auc": float(res.search.best_score_),
        "calibrated_used": res.final_is_calibrated,
        "brier": {"uncalibrated": res.brier_uncalibrated, "calibrated": res.brier_calibrated},
        "threshold": res.threshold,
        "validation_metrics": res.metrics_val.reset_index().to_dict(orient="records"),
        "test_metrics_at_threshold": res.metrics_test,
        "test_metrics_default": res.metrics_test_default,
        "test_strategies": res.strategy_test.to_dict(orient="records"),
        "gender_free_check": res.gender_free,
        "top_shap_features": res.global_importance.head(6).to_dict(orient="records"),
        "break_even_probability": business.break_even_probability(res.assumptions),
    }
    summary_path = out_dir / "results.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=float))
    written["results"] = summary_path

    written["bundle"] = models.save_bundle(res.bundle, model_path)
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the churn model end to end.")
    parser.add_argument("--data", type=Path, default=None, help="Path to the raw CSV (default: data/raw).")
    parser.add_argument("--synthetic", action="store_true",
                        help="Use generated demo data instead of the real file (NOT real data).")
    parser.add_argument("--n-iter", type=int, default=config.SEARCH_ITERATIONS)
    args = parser.parse_args(argv)

    import matplotlib
    matplotlib.use("Agg")

    if args.data is not None:
        path, is_synth = args.data, False
    elif args.synthetic:
        path, is_synth = data.resolve_data_source(allow_synthetic=True)
    else:
        path, is_synth = config.RAW_DATA_PATH, False
    raw = data.load_raw(path)  # raises a helpful DataFileMissingError if absent

    print(f"Training on {'SYNTHETIC demo data' if is_synth else 'the dataset'}: {path}")
    res = train_pipeline(raw, source_name=str(path.name), is_synthetic=is_synth, n_iter=args.n_iter)
    written = write_outputs(res)
    t = res.metrics_test
    print(f"Chosen threshold (validation expected value): {res.threshold:.3f}")
    print(f"Test PR-AUC {t['pr_auc']:.3f} | ROC-AUC {t['roc_auc']:.3f} | "
          f"recall {t['recall']:.3f} | precision {t['precision']:.3f}")
    print("Artefacts written:")
    for k, v in written.items():
        print(f"  {k:12s} {v}")


if __name__ == "__main__":
    main()
