"""Fairness of the decisions across groups (city tier, first-time vs returning customers).

Graded by the simulator (oracle truth). "Genuine" = the order would be delivered under plain COD.
Per group we report:
  genuine: any friction   share of genuine customers given any action other than plain COD (A2-A5)
  genuine: strict         share given the Rs 99 advance or prepaid only (A4, A5)
  genuine: lost           share of genuine customers who walked away
  returners: flagged      share of would-be returners given any action (equalized odds: true positive rate)
  returners: avoided      share of would-be returners who did not end up as a return
Equalized odds asks: is 'genuine: any friction' (false positive rate) and 'returners: flagged' (true positive
rate) the same in every group? Calibration (predicted vs true risk) is shown too.

Fix (if needed): a separate price per lost customer for each tier, so EVERY tier stays within the walk-away
limit, not just the average. Tuned on validation, applied once to test.
"""
import numpy as np
import pandas as pd

from src.decision.engine import abandon_rates, expected_profit
from src.decision.limits import STRICT
from src.decision.simulator import simulate, summarise


def fairness_table(sim, truth, risk, groups):
    """One row per group value (groups: Series aligned with sim)."""
    good = ~truth.rto_if_cod.astype(bool).to_numpy()
    d = pd.DataFrame({"g": np.asarray(groups), "good": good, "risk": np.asarray(risk),
                      "friction": (sim.action != "A1_allow_cod").to_numpy(),
                      "strict": sim.action.isin(STRICT).to_numpy(),
                      "lost": (~sim.proceed).to_numpy(), "returned": sim.returned.to_numpy(),
                      "cash": sim.cash.to_numpy()})
    rows = {}
    for g, x in d.groupby("g"):
        gd, bd = x[x.good], x[~x.good]
        rows[g] = {"orders": len(x), "true RTO if COD": 1 - x.good.mean(), "predicted": x.risk.mean(),
                   "customers lost": x.lost.mean(),
                   "genuine: any friction": gd.friction.mean(), "genuine: strict": gd.strict.mean(),
                   "genuine: lost": gd.lost.mean(),
                   "returners: flagged": bd.friction.mean(), "returners: avoided": 1 - bd.returned.mean(),
                   "cash per 1,000": x.cash.mean() * 1000}
    return pd.DataFrame(rows).T


def decide_with_tier_prices(p_cod, p_prepaid, eco, costs, tier, lam_by_tier, lam_tier3=0.0):
    """Like decide_with_limits, but the price per expected lost customer depends on the order's tier."""
    ep = expected_profit(p_cod, p_prepaid, eco, costs)
    t = np.asarray(tier)
    lam = pd.Series(t, index=ep.index).map(lam_by_tier).to_numpy(dtype=float)
    for action, rate in abandon_rates(costs).items():
        ep[action] -= rate * lam
    for action in STRICT:
        ep.loc[t == 3, action] -= lam_tier3
    return ep.idxmax(axis=1)


def tune_tier_prices(p_cod, p_prepaid, eco, costs, tier, truth, reactions, u, base, lam_tier3,
                     max_abandon=0.05, tol=2.0, hi=2000.0):
    """For each tier separately, the SMALLEST price per lost customer (not below `base`) that keeps that tier's
    simulated walk-aways within max_abandon. Tiers are independent: an order's decision only uses its own
    tier's price. Run on VALIDATION. Returns {tier: price}."""
    t = np.asarray(tier)
    prices = {}
    for k in sorted(np.unique(t)):
        m = t == k
        args = (p_cod[m], p_prepaid[m], eco[m], costs, t[m])
        def lost(lam):
            a = decide_with_tier_prices(*args, {k: lam}, lam_tier3)
            return 1 - simulate(a, eco[m], truth[m], costs, reactions, u[m]).proceed.mean()
        if lost(base) <= max_abandon:
            prices[int(k)] = float(base); continue
        lo, h = float(base), hi
        while h - lo > tol:
            mid = (lo + h) / 2
            lo, h = (lo, mid) if lost(mid) <= max_abandon else (mid, h)
        prices[int(k)] = h
    return prices