"""Fairness helpers: table arithmetic and per-tier prices."""
import numpy as np
import pandas as pd
import pytest

from src.audits.fairness import decide_with_tier_prices, fairness_table
from src.decision.economics import load_costs
from src.decision.limits import decide_with_limits

COSTS = load_costs()


def test_fairness_table_by_hand():
    sim = pd.DataFrame({"action": ["A1_allow_cod", "A2_confirmation", "A4_partial_advance", "A1_allow_cod"],
                        "proceed": [True, False, True, True], "returned": [False, False, False, True],
                        "cash": [100.0, 0.0, 50.0, -200.0]})
    truth = pd.DataFrame({"rto_if_cod": [False, False, True, True]})
    t = fairness_table(sim, truth, risk=[0.1, 0.2, 0.6, 0.5], groups=["a", "a", "b", "b"])
    assert t.loc["a", "genuine: any friction"] == pytest.approx(0.5)
    assert t.loc["a", "genuine: lost"] == pytest.approx(0.5)
    assert t.loc["b", "returners: flagged"] == pytest.approx(0.5)
    assert t.loc["b", "returners: avoided"] == pytest.approx(0.5)
    assert t.loc["b", "cash per 1,000"] == pytest.approx(-75_000)


def test_same_price_in_every_tier_matches_decide_with_limits():
    rng = np.random.default_rng(0)
    n = 300
    eco = pd.DataFrame({"order_value": rng.uniform(200, 3000, n), "category": "fashion"})
    from src.decision.economics import order_economics
    eco = order_economics(eco, COSTS)
    p, q, tier = rng.uniform(0.02, 0.8, n), pd.Series(rng.uniform(0.01, 0.05, n)), rng.integers(1, 4, n)
    a = decide_with_limits(p, q, eco, COSTS, tier, 150, 100)
    b = decide_with_tier_prices(p, q, eco, COSTS, tier, {1: 150, 2: 150, 3: 150}, 100)
    assert (a == b).all()