"""Cost matrix matches the money rules by hand; stricter prices push more customers away."""
import numpy as np
import pandas as pd
import pytest

from src.decision.charts import action_breakdown, cost_matrix, strictness_curve
from src.decision.simulator import simulate
from src.decision.economics import load_costs, order_economics
from src.decision.simulator import load_reactions

COSTS, RX = load_costs(), load_reactions()


def test_cost_matrix_by_hand():
    cm = cost_matrix(1000, "fashion", COSTS)
    loss = 70 + 70 + 30 + (0.08 + 12 * 0.001) * 700          # 234.4
    assert cm.loc["A1 allow COD", "delivered"] == pytest.approx(300 - 70 - 30)
    assert cm.loc["A1 allow COD", "returned (RTO)"] == pytest.approx(-loss)
    assert cm.loc["A4 Rs 99 advance", "returned (RTO)"] == pytest.approx(-loss + 99 - 0.02 * 99)
    assert cm.loc["A2 WhatsApp confirmation", "customer walks away"] == pytest.approx(-5)
    assert np.isnan(cm.loc["A1 allow COD", "customer walks away"])


def test_stricter_prices_lose_more_customers():
    rng = np.random.default_rng(0); n = 4000
    orders = pd.DataFrame({"order_value": rng.uniform(200, 3000, n), "category": "fashion"})
    eco = order_economics(orders, COSTS)
    truth = pd.DataFrame({"hidden_type": rng.choice(["genuine", "impulsive", "multi_app", "prank"], n),
                          "rto_if_cod": rng.random(n) < 0.25, "rto_if_prepaid": rng.random(n) < 0.03})
    c = strictness_curve(rng.uniform(0, 0.8, n), np.full(n, 0.03), eco, COSTS, rng.choice([1, 2, 3], n),
                         truth, RX, rng.random((n, 3)), prices=(1000, 300, 0, -300))
    assert c.abandonment.is_monotonic_increasing




def test_action_breakdown_adds_up():
    rng = np.random.default_rng(1); n = 3000
    orders = pd.DataFrame({"order_value": rng.uniform(200, 3000, n), "category": "fashion"})
    eco = order_economics(orders, COSTS)
    truth = pd.DataFrame({"hidden_type": rng.choice(["genuine", "impulsive", "multi_app", "prank"], n),
                          "rto_if_cod": rng.random(n) < 0.25, "rto_if_prepaid": rng.random(n) < 0.03})
    acts = pd.Series(rng.choice(["A1_allow_cod", "A2_confirmation", "A4_partial_advance"], n))
    bd = action_breakdown(simulate(acts, eco, truth, COSTS, RX), truth)
    assert bd.loc["A1_allow_cod", "returns_avoided"] == 0
    assert (bd.returns_avoided == bd.of_which_filtered + bd.of_which_went_ahead).all()
    assert bd.orders.sum() == n