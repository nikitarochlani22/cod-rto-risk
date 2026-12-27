"""Business limits on top of profit: at most X% of customers lost, at most Y% of tier-3 orders
given a strict action (A4 Rs 99 advance or A5 prepaid only).

How: two extra "price tags" inside the engine (Lagrangian penalties):
  lam_abandon : extra Rs charged per customer the engine expects to lose
  lam_tier3   : extra Rs charged when a strict action is used on a tier-3 order
The engine still picks the most valuable action per order, under these prices. The prices are
TUNED ON THE VALIDATION PERIOD with the simulator (the smallest prices that meet both limits,
keeping the most cash), then the chosen prices are applied ONCE to the test period.
"""
import numpy as np
import pandas as pd

from src.decision.engine import abandon_rates, expected_profit
from src.decision.simulator import simulate, summarise

STRICT = ["A4_partial_advance", "A5_prepaid_only"]


def decide_with_limits(p_cod, p_prepaid, eco, costs, tier, lam_abandon=0.0, lam_tier3=0.0):
    ep = expected_profit(p_cod, p_prepaid, eco, costs)
    for action, rate in abandon_rates(costs).items():
        ep[action] -= rate * lam_abandon
    t3 = np.asarray(tier) == 3
    for action in STRICT:
        ep.loc[t3, action] -= lam_tier3
    return ep.idxmax(axis=1)


def _evaluate(la, lt, p_cod, p_prepaid, eco, costs, tier, truth, reactions, u):
    acts = decide_with_limits(p_cod, p_prepaid, eco, costs, tier, la, lt)
    return {"lam_abandon": la, "lam_tier3": lt,
            **summarise(simulate(acts, eco, truth, costs, reactions, u), costs, tier)}


def tune_limits(p_cod, p_prepaid, eco, costs, tier, truth, reactions, u,
                max_abandon=0.05, max_tier3_strict=0.15, tier3_grid=range(0, 401, 20), tol=2.0):
    """For each tier-3 price, find (by halving) the SMALLEST abandonment price that keeps simulated
    abandonment within the limit (abandonment falls as that price rises). Keep the pair with the
    most cash that meets both limits. Returns (best row, all rows tried)."""
    args = (p_cod, p_prepaid, eco, costs, tier, truth, reactions, u)
    rows = []
    for lt in tier3_grid:
        lo, hi = 0.0, 1000.0
        r_hi = _evaluate(hi, lt, *args); rows.append(r_hi)
        if r_hi["abandonment"] > max_abandon:
            continue                                   # cannot meet the limit with this tier-3 price
        r_lo = _evaluate(lo, lt, *args); rows.append(r_lo)
        best_here = r_lo if r_lo["abandonment"] <= max_abandon else r_hi
        while best_here is r_hi and hi - lo > tol:
            mid = (lo + hi) / 2
            r = _evaluate(mid, lt, *args); rows.append(r)
            if r["abandonment"] <= max_abandon:
                hi, r_hi, best_here = mid, r, r
            else:
                lo = mid
    res = pd.DataFrame(rows)
    ok = res[(res.abandonment <= max_abandon) & (res.tier3_strict <= max_tier3_strict)]
    best = ok.sort_values("cash_per_1000", ascending=False).iloc[0] if len(ok) else None
    return best, res