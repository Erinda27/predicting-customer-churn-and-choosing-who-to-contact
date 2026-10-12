"""Expected-value logic, threshold optimisation and edge cases."""

import numpy as np
import pytest

from churn import business
from churn.config import BusinessAssumptions

A = BusinessAssumptions(offer_cost=50.0, customer_value=500.0, success_rate=0.30)


def test_expected_value_matches_hand_calculation():
    # p=0.4: 0.4 * 0.30 * 500 - 50 = 60 - 50 = 10
    assert business.expected_value_per_customer([0.4], A)[0] == pytest.approx(10.0)
    # p=0.1: 0.1 * 150 - 50 = -35 (not worth contacting)
    assert business.expected_value_per_customer([0.1], A)[0] == pytest.approx(-35.0)


def test_total_expected_value_only_counts_contacted():
    p = np.array([0.1, 0.4, 0.9])
    # contacted at t=0.3: 0.4 -> 10, 0.9 -> 0.9*150-50 = 85; total 95
    assert business.total_expected_value(p, 0.3, A) == pytest.approx(95.0)


def test_break_even_probability():
    assert business.break_even_probability(A) == pytest.approx(50 / 150)


def test_break_even_is_infinite_when_offer_cannot_pay_back():
    zero = BusinessAssumptions(offer_cost=50, customer_value=500, success_rate=0.0)
    assert business.break_even_probability(zero) == float("inf")


def test_threshold_equal_to_probability_is_contacted():
    # Ties at the threshold: >= means a customer exactly at the cut-off is contacted.
    assert business.total_expected_value([0.5], 0.5, A) == pytest.approx(0.5 * 150 - 50)


def test_optimal_threshold_is_near_break_even():
    p = np.linspace(0, 1, 2001)
    t = business.optimal_threshold(p, A)
    assert t == pytest.approx(business.break_even_probability(A), abs=0.01)


def test_optimal_threshold_rises_when_offer_cost_rises():
    p = np.linspace(0, 1, 2001)
    cheap = BusinessAssumptions(offer_cost=25, customer_value=500, success_rate=0.3)
    dear = BusinessAssumptions(offer_cost=100, customer_value=500, success_rate=0.3)
    assert business.optimal_threshold(p, dear) > business.optimal_threshold(p, cheap)


def test_optimal_threshold_falls_when_customer_value_rises():
    p = np.linspace(0, 1, 2001)
    low = BusinessAssumptions(offer_cost=50, customer_value=250, success_rate=0.3)
    high = BusinessAssumptions(offer_cost=50, customer_value=1000, success_rate=0.3)
    assert business.optimal_threshold(p, high) < business.optimal_threshold(p, low)


def test_all_zero_probabilities_contact_nobody():
    p = np.zeros(50)
    t = business.optimal_threshold(p, A)
    assert t == pytest.approx(1.0)
    assert business.total_expected_value(p, t, A) == 0.0


def test_all_one_probabilities_contact_everyone():
    p = np.ones(40)
    t = business.optimal_threshold(p, A)
    assert business.total_expected_value(p, t, A) == pytest.approx(40 * (150 - 50))


def test_empty_probabilities_are_handled():
    assert business.total_expected_value([], 0.5, A) == 0.0
    assert business.realised_value([], [], 0.5, A) == 0.0
    with pytest.raises(ValueError, match="empty"):
        business.threshold_sweep([], [], A)


def test_realised_value_uses_actual_outcomes():
    y = np.array([1, 0, 1])
    p = np.array([0.9, 0.6, 0.2])
    # contacted at 0.5: customers 0 and 1. Gains: 1*150 (churner) + 0 ; costs: 2*50.
    assert business.realised_value(y, p, 0.5, A) == pytest.approx(150 - 100)


def test_strategy_comparison_has_four_strategies_and_nobody_contacts_none():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    p = rng.uniform(0, 1, 200)
    table = business.strategy_comparison(y, p, threshold=0.335, a=A)
    assert len(table) == 4
    nobody = table.iloc[0]
    assert nobody["n_contacted"] == 0
    assert nobody["expected_value_model"] == 0.0


def test_sensitivity_grid_optimal_threshold_moves_with_cost():
    rng = np.random.default_rng(1)
    p = rng.uniform(0, 1, 500)
    y = (rng.uniform(0, 1, 500) < p).astype(int)
    grid = business.sensitivity_grid(y, p, offer_costs=(25, 100), customer_values=(500,),
                                     success_rates=(0.3,))
    low_cost = grid.loc[grid["offer_cost"] == 25, "optimal_threshold"].item()
    high_cost = grid.loc[grid["offer_cost"] == 100, "optimal_threshold"].item()
    assert high_cost > low_cost


def test_active_threshold_keeps_saved_value_when_assumptions_unchanged():
    assert business.active_threshold(0.335, A, BusinessAssumptions(50.0, 500.0, 0.30)) == 0.335


def test_active_threshold_uses_break_even_when_assumptions_change():
    dearer = BusinessAssumptions(offer_cost=100, customer_value=500, success_rate=0.3)
    assert business.active_threshold(0.335, A, dearer) == pytest.approx(100 / 150)
    hopeless = BusinessAssumptions(offer_cost=50, customer_value=500, success_rate=0.0)
    assert business.active_threshold(0.335, A, hopeless) > 1.0


def test_explain_decision_offer_only_when_above_threshold_and_positive_value():
    yes = business.explain_decision(0.6, 0.335, A)
    no_low_p = business.explain_decision(0.2, 0.335, A)
    assert yes["offer"] and yes["action"] == "Offer retention deal"
    assert not no_low_p["offer"] and no_low_p["action"] == "No action"
