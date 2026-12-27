"""Business limits: zero prices change nothing; higher prices only make the engine gentler, and only where aimed."""
import numpy as np
import pandas as pd

from src.decision.economics import load_costs, order_economics
from src.decision.engine import abandon_rates, decide
from src.decision.limits import STRICT, decide_with_limits

COSTS = load_costs()
RNG = np.random.default_rng(0)
N = 3000
ORDERS = pd.DataFrame({"order_value": RNG.uniform(150, 4000, N), "category": "fashion"})
ECO = order_economics(ORDERS, COSTS)
P, Q, TIER = RNG.uniform(0, 0.9, N), RNG.uniform(0.01, 0.06, N), RNG.choice([1, 2, 3], N)


def test_zero_prices_equal_the_plain_engine():
    assert (decide_with_limits(P, Q, ECO, COSTS, TIER, 0, 0).to_numpy() == decide(P, Q, ECO, COSTS).action.to_numpy()).all()


def test_higher_abandonment_price_never_raises_expected_abandonment():
    rates = abandon_rates(COSTS)
    exp = [decide_with_limits(P, Q, ECO, COSTS, TIER, la, 0).map(rates).mean() for la in [0, 100, 300, 1000]]
    assert all(a >= b - 1e-12 for a, b in zip(exp, exp[1:]))


def test_tier3_price_only_changes_tier3_orders():
    base = decide_with_limits(P, Q, ECO, COSTS, TIER, 0, 0)
    t3 = decide_with_limits(P, Q, ECO, COSTS, TIER, 0, 500)
    assert (base[TIER != 3] == t3[TIER != 3]).all()
    assert t3[TIER == 3].isin(STRICT).mean() <= base[TIER == 3].isin(STRICT).mean()