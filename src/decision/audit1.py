"""Audit #1: how the "public" savings formula overstates (or misstates) what an RTO policy really earns.

Many public RTO projects report savings as:
    claimed savings = (RTO orders the model flags) x (cost of one RTO)
i.e. they assume every flagged order that would have come back is SAVED, and that flagging is FREE.

For the SAME decisions, we compare that claim with the TRUE change in cash from the simulator,
which also counts: genuine customers who walk away (lost sales), the cost of the actions
(messages, discounts, payment fees), flagged returners who still ship and come back, and
returners who are stopped but would have cost less than the average.

Formulas compared (all per 1,000 orders, vs allowing all COD):
  A "caught x cost"        : flagged orders that would return x average RTO loss          (most common)
  B "caught x own cost"    : the same, with each order's own RTO loss                      (fairer amount, same idea)
  C "caught - wrong flags" : A minus flagged orders that would deliver x average delivered profit
                             (assumes every flagged order is blocked)
  TRUE                     : simulator cash with the policy minus simulator cash with allow-all
"""
import numpy as np
import pandas as pd

FLAGGED = ["A2_confirmation", "A3_upi_discount", "A4_partial_advance", "A5_prepaid_only"]


def public_claims(actions, truth, eco):
    flagged = np.asarray(pd.Series(actions).isin(FLAGGED))
    bad = truth.rto_if_cod.to_numpy().astype(bool)
    loss = eco.rto_loss.to_numpy()
    deliver = (eco.margin_profit - eco.cod_fee).to_numpy()
    n = len(flagged) / 1000
    tp, fp = flagged & bad, flagged & ~bad
    return {
        "flagged per 1,000": flagged.sum() / n,
        "flagged that would return (\"RTOs caught\")": tp.sum() / n,
        "share of all RTOs \"caught\"": tp.sum() / max(bad.sum(), 1),
        "A caught x average RTO cost": tp.sum() * loss.mean() / n,
        "B caught x own RTO cost": loss[tp].sum() / n,
        "C caught minus wrong flags": (tp.sum() * loss.mean() - fp.sum() * deliver.mean()) / n,
    }


def audit(policies, sims, allow_sim, truth, eco):
    """policies: {name: actions}; sims: {name: simulator output}. Returns one row per policy."""
    rows = {}
    for name, acts in policies.items():
        c = public_claims(acts, truth, eco)
        s = sims[name]
        true_gain = (s.cash.mean() - allow_sim.cash.mean()) * 1000
        rtos_avoided = (allow_sim.returned.sum() - s.returned.sum()) / len(s) * 1000
        rows[name] = {**c, "TRUE gain (simulator)": true_gain,
                      "true RTOs avoided per 1,000": rtos_avoided,
                      "true share of RTOs avoided": (allow_sim.returned.sum() - s.returned.sum()) / max(allow_sim.returned.sum(), 1),
                      "A overstates by": c["A caught x average RTO cost"] / true_gain - 1 if true_gain > 0 else np.nan,
                      "B overstates by": c["B caught x own RTO cost"] / true_gain - 1 if true_gain > 0 else np.nan}
    return pd.DataFrame(rows).T


def bridge(sim, allow_sim, truth):
    """Split the TRUE gain (policy cash - allow-all cash, same orders) by what happened to each order.
    Groups always add up to the true gain."""
    bad = truth.rto_if_cod.to_numpy().astype(bool)
    diff = sim.cash.to_numpy() - allow_sim.cash.to_numpy()
    flagged = sim.action.isin(FLAGGED).to_numpy()
    left, ret = ~sim.proceed.to_numpy(), sim.returned.to_numpy()
    groups = {
        "returns avoided (would-be returner not shipped or accepted)": flagged & bad & ~ret,
        "flagged returners that still came back (Rs 99 kept, fees)": flagged & bad & ret,
        "genuine customers who walked away (lost sales)": flagged & ~bad & left,
        "genuine customers who went ahead (message, discount, fees)": flagged & ~bad & ~left,
        "not flagged (plain COD)": ~flagged,
    }
    n = len(diff) / 1000
    return pd.DataFrame({"orders per 1,000": {k: m.sum() / n for k, m in groups.items()},
                         "Rs per 1,000 orders": {k: diff[m].sum() / n for k, m in groups.items()}})