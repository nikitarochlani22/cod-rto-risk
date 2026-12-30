"""WhatsApp A/B test helpers (src/experiments/ab_test.py), on made-up orders: no project data needed."""
import numpy as np
import pandas as pd

from src.decision.economics import load_costs
from src.decision.simulator import load_reactions
from src.experiments.ab_test import (analyse, assign, mock_experiment, n_per_arm_mean, n_per_arm_proportions,
                                     true_effect)


def _world(n=40_000, seed=0):
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame({"customer_id": [f"C{i}" for i in rng.integers(0, n // 2, n)], "tier": rng.choice([1, 2, 3], n)})
    v = rng.uniform(400, 2500, n)
    eco = pd.DataFrame({"order_value": v, "margin_profit": 0.3 * v, "cod_fee": 30.0, "rto_loss": 170 + 0.05 * v,
                        "upi_fee_rate": 0.02})
    truth = pd.DataFrame({"hidden_type": rng.choice(["genuine", "impulsive", "multi_app", "prank"], n, p=[.75, .15, .07, .03]),
                          "rto_if_cod": rng.random(n) < 0.3, "rto_if_prepaid": rng.random(n) < 0.03})
    return orders, eco, truth


def test_assignment_is_stable_balanced_and_by_unit():
    ids = pd.Series([f"C{i}" for i in range(20_000)])
    a, b = assign(ids), assign(ids)
    assert (a == b).all() and abs((a == "treatment").mean() - 0.5) < 0.02
    assert (assign(ids, salt="other") != a).mean() > 0.4            # a new salt gives a new split
    twice = pd.Series(["C1", "C1", "C2", "C2"])
    arm = assign(twice)
    assert arm[0] == arm[1] and arm[2] == arm[3]                       # one customer, one arm


def test_sample_sizes_match_the_textbook():
    assert abs(n_per_arm_proportions(0.5, 0.6) - 388) <= 2
    assert n_per_arm_mean(1.0, 0.2) == 393


def test_analysis_recovers_a_known_difference():
    rng = np.random.default_rng(1)
    n = 50_000
    d = pd.DataFrame({"arm": np.repeat(["control", "treatment"], n), "proceed": True,
                      "returned": np.r_[rng.random(n) < 0.30, rng.random(n) < 0.21],
                      "cash": np.r_[rng.normal(170, 300, n), rng.normal(200, 300, n)]})
    arms, eff, ro = analyse(d, n_boot=200)
    c = eff.loc["cash per order"]
    assert c.ci_low < 30 < c.ci_high and c.p_value < 1e-6
    assert abs(ro.loc["rto_multiplier", "estimate"] - 0.7) < 0.03 and ro.loc["accept_rate", "estimate"] == 1.0


def test_mock_test_recovers_the_simulator_truth_and_aa_finds_nothing():
    orders, eco, truth = _world()
    costs, rx = load_costs(), load_reactions()
    tru = true_effect(eco, truth, costs, rx)
    runs = [analyse(mock_experiment(orders, eco, truth, costs, rx, seed=s), n_boot=100) for s in range(10)]
    cash = [r[1].loc["cash per order"] for r in runs]
    assert abs(np.mean([c.difference for c in cash]) - tru["cash per order"]) < 2      # no bias (Rs per order)
    assert np.mean([c.ci_low < tru["cash per order"] < c.ci_high for c in cash]) >= 0.8
    mult = [r[2].loc["rto_multiplier"] for r in runs]
    assert abs(np.mean([m.estimate for m in mult]) - tru["rto_multiplier"]) < 0.02
    _, eff_aa, _ = analyse(mock_experiment(orders, eco, truth, costs, rx, seed=4, aa=True), n_boot=50)
    assert eff_aa.loc["cash per order", "ci_low"] < 0 < eff_aa.loc["cash per order", "ci_high"]
