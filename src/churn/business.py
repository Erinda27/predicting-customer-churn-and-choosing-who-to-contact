"""Expected-value decision layer.

Core idea: contacting a customer with churn probability p has expected net value
    EV(p) = p * success_rate * customer_value - offer_cost
A false positive wastes the offer cost; a false negative forfeits the chance to save
the customer. The threshold that maximises total value therefore depends on costs,
not on a universal 0.5. With calibrated probabilities the optimum is the break-even
probability  p* = offer_cost / (success_rate * customer_value).

Selection rule: thresholds are chosen on the validation set using the model's own
predicted probabilities. The test set is then used once to report realised value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from churn import config
from churn.config import BusinessAssumptions


def _value_per_saved_customer(a: BusinessAssumptions) -> float:
    return a.success_rate * a.customer_value


def expected_value_per_customer(p, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS) -> np.ndarray:
    """Expected net value (GBP) of making an offer to each customer with probability ``p``."""
    p = np.asarray(p, dtype=float)
    return p * _value_per_saved_customer(a) - a.offer_cost


def break_even_probability(a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS) -> float:
    """Churn probability above which an offer has positive expected value.

    Returns +inf when the offer can never pay back (zero success rate or value).
    """
    denom = _value_per_saved_customer(a)
    return float("inf") if denom <= 0 else a.offer_cost / denom


def total_expected_value(p, threshold: float, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS) -> float:
    """Sum of expected net value over customers contacted (p >= threshold).

    An empty input returns 0.0 (nobody contacted, nothing gained).
    """
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        return 0.0
    contacted = p >= threshold
    return float(expected_value_per_customer(p[contacted], a).sum())


def realised_value(y_true, p, threshold: float, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS) -> float:
    """Expected value of the decision using actual outcomes instead of predicted probabilities.

    Each contacted churner contributes success_rate * customer_value. Every contacted
    customer pays offer_cost. Used for reporting on the test set only.
    """
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    if y.size == 0:
        return 0.0
    contacted = p >= threshold
    gains = y[contacted] * _value_per_saved_customer(a)
    return float(gains.sum() - contacted.sum() * a.offer_cost)


def threshold_grid(step: float = config.THRESHOLD_GRID_STEP) -> np.ndarray:
    """Candidate thresholds from 0 to 1 inclusive."""
    n = int(round(1 / step))
    return np.round(np.linspace(0.0, 1.0, n + 1), 6)


def threshold_sweep(y_true, p, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS,
                    grid: np.ndarray | None = None) -> pd.DataFrame:
    """Value and volume for each candidate threshold."""
    p = np.asarray(p, dtype=float)
    if p.size == 0:
        raise ValueError("Cannot sweep thresholds on an empty set of probabilities.")
    grid = threshold_grid() if grid is None else np.asarray(grid)
    y = np.asarray(y_true).astype(int)
    rows = []
    for t in grid:
        contacted = p >= t
        n_c = int(contacted.sum())
        rows.append(
            {
                "threshold": float(t),
                "n_contacted": n_c,
                "expected_value": total_expected_value(p, t, a),
                "realised_value": realised_value(y, p, t, a),
                "churners_reached": int(y[contacted].sum()),
                "precision_of_contacts": float(y[contacted].mean()) if n_c else np.nan,
            }
        )
    return pd.DataFrame(rows)


def optimal_threshold(p, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS,
                      grid: np.ndarray | None = None) -> float:
    """Threshold that maximises total expected value.

    Ties (several thresholds producing the same value) resolve to the highest threshold,
    which contacts the fewest customers for the same expected gain.
    """
    sweep = threshold_sweep(np.zeros(len(np.asarray(p))), p, a, grid)
    values = sweep["expected_value"].to_numpy()
    best = values.max()
    candidates = np.flatnonzero(np.isclose(values, best, rtol=0, atol=1e-9))
    return float(sweep["threshold"].iloc[candidates[-1]])


def strategy_comparison(y_true, p, threshold: float, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS,
                        default_threshold: float = config.DEFAULT_THRESHOLD) -> pd.DataFrame:
    """Compare contacting nobody, everybody, the default 0.5 cut-off and the optimal threshold."""
    y = np.asarray(y_true).astype(int)
    p = np.asarray(p, dtype=float)
    strategies = {
        "Contact nobody": 1.01,  # above any probability, so nobody is contacted
        "Contact everyone": 0.0,
        f"Default threshold ({default_threshold:.2f})": default_threshold,
        f"Optimal threshold ({threshold:.3f})": threshold,
    }
    rows = []
    for name, t in strategies.items():
        contacted = p >= t
        rows.append(
            {
                "strategy": name,
                "threshold": round(float(t), 3),
                "n_contacted": int(contacted.sum()),
                "churners_reached": int(y[contacted].sum()),
                "churners_missed": int(y.sum() - y[contacted].sum()),
                "expected_value_model": total_expected_value(p, t, a),
                "realised_value": realised_value(y, p, t, a),
            }
        )
    return pd.DataFrame(rows)


def sensitivity_grid(
    y_true,
    p,
    base: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS,
    offer_costs=(25, 50, 75, 100),
    customer_values=(250, 500, 750, 1000),
    success_rates=(0.10, 0.20, 0.30, 0.40, 0.50),
) -> pd.DataFrame:
    """Optimal threshold and value for each combination of cost assumptions.

    Each row reports the threshold optimised for that scenario and its realised value,
    so the table shows how the decision rule itself should change.
    """
    rows = []
    for cost in offer_costs:
        for value in customer_values:
            for rate in success_rates:
                a = BusinessAssumptions(offer_cost=float(cost), customer_value=float(value),
                                        success_rate=float(rate), currency=base.currency)
                t = optimal_threshold(p, a)
                rows.append(
                    {
                        "offer_cost": cost,
                        "customer_value": value,
                        "success_rate": rate,
                        "optimal_threshold": t,
                        "break_even": break_even_probability(a),
                        "expected_value_model": total_expected_value(p, t, a),
                        "realised_value": realised_value(y_true, p, t, a),
                        "n_contacted": int((np.asarray(p) >= t).sum()),
                    }
                )
    return pd.DataFrame(rows)


def active_threshold(saved_threshold: float, saved: BusinessAssumptions,
                     current: BusinessAssumptions) -> float:
    """Threshold to apply when a user may have changed the cost assumptions.

    The saved threshold was optimised on validation data for the saved assumptions, so it
    is reused unchanged when they still hold. When they differ, the saved value is stale:
    for calibrated probabilities the value-maximising rule is then the break-even
    probability for the new costs. Values above 1 mean "contact nobody".
    """
    same = (np.isclose(saved.offer_cost, current.offer_cost)
            and np.isclose(saved.customer_value, current.customer_value)
            and np.isclose(saved.success_rate, current.success_rate))
    if same:
        return float(saved_threshold)
    return float(min(break_even_probability(current), 1.01))


def explain_decision(p: float, threshold: float, a: BusinessAssumptions = config.DEFAULT_ASSUMPTIONS) -> dict:
    """Recommendation for a single customer, with the reasoning spelled out."""
    ev = float(expected_value_per_customer(np.array([p]), a)[0])
    offer = (p >= threshold) and (ev > 0)
    return {
        "churn_probability": float(p),
        "expected_value": ev,
        "threshold": float(threshold),
        "offer": bool(offer),
        "action": "Offer retention deal" if offer else "No action",
    }
