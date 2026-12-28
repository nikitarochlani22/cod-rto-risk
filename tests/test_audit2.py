"""Audit #2: cost of the old rule is computed per order by the money rules."""
import numpy as np
import pandas as pd
import pytest

from src.audits.audit2 import cost_of_old_rule, summarise_cost
from src.decision.economics import load_costs

COSTS = load_costs()


def test_cost_of_old_rule_by_hand():
    blocked = pd.DataFrame({"order_value": [1000, 1000, 1000, 1000], "category": "fashion",
                            "block_reason": "high_value",
                            "policy_response": ["abandoned", "abandoned", "paid_prepaid", "paid_prepaid"],
                            "rto_if_cod": [True, False, True, False], "rto_if_prepaid": [False, False, True, False]})
    pc = cost_of_old_rule(blocked, COSTS)
    loss = 70 + 70 + 30 + (0.08 + 0.012) * 700
    assert pc.cash_if_cod.tolist() == pytest.approx([-loss, 200, -loss, 200])
    assert pc.cash_old_rule.tolist() == pytest.approx([0, 0, -(loss + 20), 230 - 20])
    s = summarise_cost(pc)
    assert s.loc["all blocked", "genuine customers lost per 1,000"] == pytest.approx(250)
    assert s.loc["all blocked", "total effect (Rs)"] == pytest.approx(pc.effect_of_rule.sum())