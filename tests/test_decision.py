"""Decision layer: the money formulas are right, the engine picks the best action, and it never peeks at the truth."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.decision.economics import load_costs, order_economics
from src.decision.engine import ACTIONS, decide, expected_profit

ROOT = Path(__file__).resolve().parents[1]
COSTS = load_costs()


def one_order(value=1000, category="fashion"):
    return order_economics(pd.DataFrame({"order_value": [value], "category": [category]}), COSTS)


def test_order_economics_by_hand():
    e = one_order(1000, "fashion").iloc[0]
    assert e.margin_profit == pytest.approx(0.30 * 1000 - 70)                     # 230
    goods = 1000 * 0.70
    assert e.rto_loss == pytest.approx(70 + 70 + 30 + (0.08 + 12 * 0.001) * goods)  # 234.4


def test_expected_profit_by_hand():
    e = one_order(1000, "fashion")
    costs = {**COSTS, "lost_customer": {"cost_per_abandon": 0}}     # money formulas alone
    ep = expected_profit([0.20], [0.03], e, costs).iloc[0]
    deliver_cod, loss = 230 - 30, 234.4
    assert ep.A1_allow_cod == pytest.approx(0.8 * deliver_cod - 0.2 * loss)
    assert ep.A2_confirmation == pytest.approx(0.95 * (0.86 * deliver_cod - 0.14 * loss) - 5)
    fee = 0.02 * 1000
    prepaid = 0.97 * (230 - fee) - 0.03 * (loss + fee)
    assert ep.A3_upi_discount == pytest.approx(0.35 * (prepaid - 40) + 0.60 * (0.8 * deliver_cod - 0.2 * loss))
    p4, fee4 = 0.08, 0.02 * 99
    assert ep.A4_partial_advance == pytest.approx(0.75 * ((1 - p4) * (deliver_cod - fee4) - p4 * (loss - 99 + fee4)))
    assert ep.A5_prepaid_only == pytest.approx(0.40 * prepaid)


def test_lost_customer_cost_is_charged_per_walkaway():
    e = one_order(1000, "fashion")
    free = expected_profit([0.20], [0.03], e, {**COSTS, "lost_customer": {"cost_per_abandon": 0}}).iloc[0]
    paid = expected_profit([0.20], [0.03], e, {**COSTS, "lost_customer": {"cost_per_abandon": 100}}).iloc[0]
    walkaway = {"A1_allow_cod": 0.0, "A2_confirmation": 0.05, "A3_upi_discount": 0.05,
                "A4_partial_advance": 0.25, "A5_prepaid_only": 0.60}
    for action, rate in walkaway.items():
        assert free[action] - paid[action] == pytest.approx(rate * 100)


def test_engine_picks_the_highest_expected_profit():
    rng = np.random.default_rng(0)
    orders = pd.DataFrame({"order_value": rng.uniform(150, 5000, 500),
                           "category": rng.choice(list(COSTS["rto"]["damage_rate_by_category"]), 500)})
    e = order_economics(orders, COSTS)
    d = decide(rng.uniform(0, 1, 500), rng.uniform(0, 0.1, 500), e, COSTS)
    ep = d[["ep_" + a for a in ACTIONS]].to_numpy()
    assert np.allclose(d.expected_profit, ep.max(axis=1))
    assert (d.action.to_numpy() == np.array(ACTIONS)[ep.argmax(axis=1)]).all()


def test_safe_orders_get_cod_and_very_risky_orders_do_not():
    e = one_order(2000, "home")
    assert decide([0.01], [0.01], e, COSTS).action.iloc[0] == "A1_allow_cod"
    assert decide([0.95], [0.03], e, COSTS).action.iloc[0] != "A1_allow_cod"


def test_decision_code_never_reads_the_truth():
    """The engine decides with what a company knows: no oracle, no hidden types, no true outcomes."""
    for f in ["economics.py", "engine.py", "prepaid.py"]:
        text = (ROOT / "src" / "decision" / f).read_text(encoding="utf-8")
        for banned in ["orders_oracle", "hidden_type", "rto_if_cod", "rto_if_prepaid", "p_true"]:
            assert banned not in text, f"{f} mentions {banned}"