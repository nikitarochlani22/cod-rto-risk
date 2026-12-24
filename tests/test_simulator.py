"""Simulator: reproduces reality for allow-all, uses the same draws for every policy, and keeps its truth to itself."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decision.economics import load_costs, order_economics
from src.decision.simulator import load_reactions, simulate

ROOT = Path(__file__).resolve().parents[1]
COSTS, RX = load_costs(), load_reactions()


def tiny_world(n=4000, seed=1):
    rng = np.random.default_rng(seed)
    orders = pd.DataFrame({"order_value": rng.uniform(200, 3000, n), "category": "fashion"})
    truth = pd.DataFrame({"hidden_type": rng.choice(["genuine", "impulsive", "multi_app", "prank"], n),
                          "rto_if_cod": rng.random(n) < 0.25, "rto_if_prepaid": rng.random(n) < 0.03})
    return order_economics(orders, COSTS), truth


def test_allow_all_reproduces_the_true_cod_outcomes():
    eco, truth = tiny_world()
    s = simulate(pd.Series("A1_allow_cod", index=eco.index), eco, truth, COSTS, RX)
    assert s.proceed.all() and (s.returned.to_numpy() == truth.rto_if_cod.to_numpy()).all()
    expected = np.where(truth.rto_if_cod, -eco.rto_loss, eco.margin_profit - eco.cod_fee)
    assert np.allclose(s.cash, expected)


def test_same_decisions_same_result():
    eco, truth = tiny_world()
    acts = pd.Series(np.random.default_rng(2).choice(list(RX)[1:], len(eco)), index=eco.index)
    assert simulate(acts, eco, truth, COSTS, RX).equals(simulate(acts, eco, truth, COSTS, RX))


def test_prepaid_only_ships_prepaid_and_never_more_orders():
    eco, truth = tiny_world()
    s = simulate(pd.Series("A5_prepaid_only", index=eco.index), eco, truth, COSTS, RX)
    assert (s.prepaid == s.proceed).all() and s.proceed.mean() < 0.6
    assert (s.returned <= truth.rto_if_prepaid.to_numpy()).all()


def test_engine_never_reads_the_simulator_world():
    for f in ["economics.py", "engine.py", "prepaid.py", "policies.py"]:
        text = (ROOT / "src" / "decision" / f).read_text(encoding="utf-8")
        assert "simulator.yaml" not in text and "load_reactions" not in text, f