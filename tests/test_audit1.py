"""Audit #1: the public formula counts what it says; the true-gain bridge always adds up."""
import numpy as np
import pandas as pd
import pytest

from src.decision.audit1 import bridge, public_claims
from src.decision.economics import load_costs, order_economics
from src.decision.simulator import load_reactions, simulate

COSTS, RX = load_costs(), load_reactions()


def world(n=3000, seed=2):
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame({"order_value": rng.uniform(200, 3000, n), "category": "fashion"})
    truth = pd.DataFrame({"hidden_type": rng.choice(["genuine", "impulsive", "multi_app", "prank"], n),
                          "rto_if_cod": rng.random(n) < 0.25, "rto_if_prepaid": rng.random(n) < 0.03})
    return order_economics(orders, COSTS), truth, rng


def test_public_formula_by_hand():
    eco, truth, _ = world()
    assert public_claims(pd.Series("A1_allow_cod", index=eco.index), truth, eco)["flagged per 1,000"] == 0
    c = public_claims(pd.Series("A4_partial_advance", index=eco.index), truth, eco)
    caught = truth.rto_if_cod.sum() / len(eco) * 1000
    assert c["flagged that would return (\"RTOs caught\")"] == pytest.approx(caught)
    assert c["A caught x average RTO cost"] == pytest.approx(caught * eco.rto_loss.mean())


def test_bridge_adds_up_to_the_true_gain():
    eco, truth, rng = world()
    acts = pd.Series(rng.choice(["A1_allow_cod", "A2_confirmation", "A3_upi_discount", "A4_partial_advance"], len(eco)))
    s = simulate(acts, eco, truth, COSTS, RX)
    a = simulate(pd.Series("A1_allow_cod", index=eco.index), eco, truth, COSTS, RX)
    b = bridge(s, a, truth)
    assert b["Rs per 1,000 orders"].sum() == pytest.approx((s.cash.mean() - a.cash.mean()) * 1000)
    assert b["orders per 1,000"].sum() == pytest.approx(1000)