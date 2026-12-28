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




def test_ipw_weights_upweight_hidden_segment():
    from src.audits.audit2 import ipw_weights
    split = {"train": ["2025-04-01", "2025-12-31"], "val": ["2026-01-01", "2026-01-31"]}
    ts = pd.Timestamp("2025-05-01")
    oracle = pd.DataFrame({"order_id": range(6), "typed_pincode": [1, 1, 1, 1, 2, 2],
                           "order_value": [500, 500, 4000, 4000, 500, 500],
                           "intended_payment": "COD", "order_ts": ts})
    fit = oracle[oracle.order_id.isin([0, 1, 2, 4])]          # one of two expensive orders seen, one of two blacklisted
    w, prop = ipw_weights(fit, oracle, blacklist={2}, split=split)
    assert prop.loc["high_value", "propensity"] == pytest.approx(0.5)
    assert w.loc[2] == pytest.approx(2 * w.loc[0])            # half seen -> twice the weight
    assert w.mean() == pytest.approx(1)


def test_holdout_sets_plain_cod():
    from src.audits.audit2 import holdout
    acts = pd.Series("A4_partial_advance", index=range(20000))
    new, h = holdout(acts, 0.05)
    assert 0.04 < h.mean() < 0.06
    assert (new[h] == "A1_allow_cod").all() and (new[~h] == "A4_partial_advance").all()