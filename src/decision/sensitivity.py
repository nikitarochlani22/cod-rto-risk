"""Sensitivity analysis: does the policy still win if our assumptions are wrong?

The policy is FROZEN (decisions made with the base assumptions, limit prices tuned on validation).
Each scenario changes only the "real world" it is graded in:
  - a money assumption (margin, shipping, RTO costs, damage, COD fee, discount), or
  - how well an action really works in the simulator (WhatsApp / Rs 99 advance effect, UPI switch rate,
    how many customers go ahead).
Then every policy is re-graded on the same orders and draws, and we report the gain over allowing all COD.
"""
import copy

import numpy as np
import pandas as pd

from src.decision.economics import order_economics
from src.decision.simulator import simulate, summarise

TYPES = ["genuine", "impulsive", "multi_app", "prank"]


def set_cost(costs, path, value):
    """Copy of costs with one nested value changed, e.g. path=("margin", "gross_margin_rate")."""
    c = copy.deepcopy(costs)
    d = c
    for k in path[:-1]:
        d = d[k]
    d[path[-1]] = value
    return c


def scale_damage(costs, factor):
    c = copy.deepcopy(costs)
    c["rto"]["damage_rate_by_category"] = {k: v * factor for k, v in c["rto"]["damage_rate_by_category"].items()}
    return c


def action_effect(reactions, action, factor):
    """How well A2 / A4 really filter bad orders. factor 1 = as assumed, 0 = no effect at all
    (people about to refuse go ahead as often as everyone else, and still refuse), 1.5 = stronger."""
    r = copy.deepcopy(reactions)
    for t in TYPES:
        x = r[action][t]
        gd, gr, st = x["go_if_deliver"], x["go_if_rto"], x["still_rto"]
        x["go_if_rto"] = float(np.clip(gd - factor * (gd - gr), 0, 1))
        x["still_rto"] = float(np.clip(1 - factor * (1 - st), 0, 1))
    return r


def go_ahead(reactions, action, factor):
    """Scale how many customers go ahead under an action (e.g. 0.8 = 20% fewer pay the Rs 99 advance)."""
    r = copy.deepcopy(reactions)
    for t in TYPES:
        for k in ("go_if_deliver", "go_if_rto"):
            if k in r[action][t]:
                r[action][t][k] = float(np.clip(r[action][t][k] * factor, 0, 1))
    return r


def upi_switch(reactions, factor):
    """Scale how many customers switch to UPI when offered the discount (the rest stay COD)."""
    r = copy.deepcopy(reactions)
    for t in TYPES:
        x = r["A3_upi_discount"][t]
        total = x["switch"] + x["stay"]
        x["switch"] = float(np.clip(x["switch"] * factor, 0, total))
        x["stay"] = total - x["switch"]
    return r


def grade(policies, orders, truth, costs, reactions, u, tier):
    """Re-grade frozen decisions in a changed world. Returns {policy: summary}."""
    eco = order_economics(orders, costs)
    return {k: summarise(simulate(a, eco, truth, costs, reactions, u), costs, tier) for k, a in policies.items()}


def run_scenarios(policies, scenarios, orders, truth, costs, reactions, u, tier, base="allow"):
    """scenarios: list of (group, label, costs, reactions). Returns one row per scenario x policy."""
    rows = []
    for group, label, c, r in scenarios:
        res = grade(policies, orders, truth, c, r, u, tier)
        for k, s in res.items():
            rows.append({"assumption": group, "setting": label, "policy": k, **s,
                         "gain_vs_allow_all": s["cash_per_1000"] - res[base]["cash_per_1000"]})
    return pd.DataFrame(rows)