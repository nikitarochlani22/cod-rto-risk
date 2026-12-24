"""Simulator: grades decisions in the "real world" of the generator.

For every order it knows what the decision engine does NOT: the hidden customer type and the
true outcome if the order is shipped COD (rto_if_cod) or prepaid (rto_if_prepaid), both from the
oracle. Customer reactions come from config/simulator.yaml (per hidden type).

Every policy is graded on the SAME random draws per order (common random numbers), so a
difference between two policies comes from their decisions, not from luck.

Cash per order (Rs):
  abandoned                  0 (counted separately as a lost customer)
  COD delivered              margin_profit - COD fee                  (- Rs 99 advance fee for A4)
  COD returned              -RTO loss                                (+ Rs 99 kept for A4)
  prepaid delivered          margin_profit - UPI fee (- discount for A3)
  prepaid returned          -(RTO loss + UPI fee)
  A2 message cost            charged on every order asked
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_reactions(path=ROOT / "config" / "simulator.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def truth_for(orders, root=ROOT):
    """Hidden type and true outcomes for these orders (oracle). Simulator only."""
    o = pd.read_parquet(root / "data" / "generated" / "orders_oracle.parquet",
                        columns=["order_id", "hidden_type", "rto_if_cod", "rto_if_prepaid"])
    return orders[["order_id"]].merge(o, on="order_id", how="left").set_index(orders.index)


def draws(n, seed):
    """Three fixed random numbers per order, shared by every policy."""
    rng = np.random.default_rng(seed)
    return rng.random((n, 3))


def simulate(actions, eco, truth, costs, reactions, u=None):
    """actions: Series of action names (one per order). Returns DataFrame with cash, outcome flags."""
    n = len(actions)
    u = draws(n, reactions["seed"]) if u is None else u
    a = costs["actions"]
    act = np.asarray(actions)
    typ = truth.hidden_type.to_numpy()
    rto_c = truth.rto_if_cod.to_numpy().astype(bool)
    rto_p = truth.rto_if_prepaid.to_numpy().astype(bool)
    V = eco.order_value.to_numpy()
    margin, loss, cod_fee = eco.margin_profit.to_numpy(), eco.rto_loss.to_numpy(), eco.cod_fee.to_numpy()
    fee = eco.upi_fee_rate.to_numpy() * V

    proceed = np.zeros(n, bool); prepaid = np.zeros(n, bool); returned = np.zeros(n, bool)
    cash = np.zeros(n)
    for action in np.unique(act):
        for t in np.unique(typ):
            m = (act == action) & (typ == t)
            if not m.any():
                continue
            r = reactions[action][t]
            if action == "A3_upi_discount":
                sw = u[m, 0] < r["switch"]
                st = (~sw) & (u[m, 0] < r["switch"] + r["stay"])
                proceed[m] = sw | st
                prepaid[m] = sw
                returned[m] = np.where(sw, rto_p[m], st & rto_c[m])
                continue
            go = np.where(rto_c[m], u[m, 0] < r["go_if_rto"], u[m, 0] < r["go_if_deliver"])
            proceed[m] = go
            if action == "A5_prepaid_only":
                prepaid[m] = go
                returned[m] = go & rto_p[m]
            else:
                returned[m] = go & rto_c[m] & (u[m, 1] < r["still_rto"])

    cod = proceed & ~prepaid
    cash = np.where(cod & ~returned, margin - cod_fee, 0.0)
    cash = np.where(cod & returned, -loss, cash)
    cash = np.where(prepaid & ~returned, margin - fee, cash)
    cash = np.where(prepaid & returned, -(loss + fee), cash)
    is_ = lambda name: act == name
    cash -= np.where(is_("A2_confirmation"), a["A2_confirmation"]["extra_cost"], 0)
    cash -= np.where(is_("A3_upi_discount") & prepaid & ~returned, a["A3_upi_discount"]["discount"], 0)
    a4 = a["A4_partial_advance"]
    adv_fee = a4["upi_fee_rate"] * a4["advance"]
    cash += np.where(is_("A4_partial_advance") & cod, -adv_fee + np.where(returned, a4["advance"], 0), 0)
    return pd.DataFrame({"action": act, "proceed": proceed, "prepaid": prepaid,
                         "returned": returned, "cash": cash}, index=actions.index)


def summarise(sim, costs, tier=None):
    """Per-1,000-order totals: cash profit, value after the lost-customer cost, abandonment, RTO, actions."""
    lost = costs.get("lost_customer", {}).get("cost_per_abandon", 0)
    out = {"cash_per_1000": sim.cash.mean() * 1000,
           "value_per_1000": (sim.cash - lost * ~sim.proceed).mean() * 1000,
           "abandonment": 1 - sim.proceed.mean(),
           "rto_rate_shipped": sim.returned.sum() / max(sim.proceed.sum(), 1),
           "rtos_per_1000": sim.returned.mean() * 1000}
    if tier is not None:
        strict = sim.action.isin(["A4_partial_advance", "A5_prepaid_only"])
        out["tier3_strict"] = strict[np.asarray(tier) == 3].mean()
    return out