"""Decision engine: for each order, the expected profit of the 5 actions, and the best one.

    E[profit | action] = P(proceed) x [ (1 - P(RTO)) x delivered profit - P(RTO) x RTO loss ] - upfront cost
                         - P(abandon) x lost-customer cost

A customer who walks away is not free: the lost-customer cost (config/costs.yaml) stands for the
future profit lost when they leave. Without it a pure profit maximiser pushes away a quarter of customers.

The engine only knows what a company would know at checkout: the model's COD risk, a prepaid
risk estimated from logged prepaid orders, the order's value and category, and AVERAGE customer
reactions from config/costs.yaml. It never sees the oracle or hidden customer types.
"""
import numpy as np
import pandas as pd

ACTIONS = ["A1_allow_cod", "A2_confirmation", "A3_upi_discount", "A4_partial_advance", "A5_prepaid_only"]
LABELS = {"A1_allow_cod": "A1 allow COD", "A2_confirmation": "A2 WhatsApp/IVR confirmation",
          "A3_upi_discount": "A3 UPI discount", "A4_partial_advance": "A4 Rs 99 advance",
          "A5_prepaid_only": "A5 prepaid only"}


def _cod_branch(p, eco):
    """Expected profit of shipping as COD with RTO probability p."""
    return (1 - p) * (eco.margin_profit - eco.cod_fee) - p * eco.rto_loss


def _prepaid_branch(q, eco):
    """Expected profit of shipping prepaid with RTO probability q (payment fee kept by the gateway; refund on RTO)."""
    fee = eco.upi_fee_rate * eco.order_value
    return (1 - q) * (eco.margin_profit - fee) - q * (eco.rto_loss + fee)


def abandon_rates(costs):
    """Share of customers who walk away under each action (average reactions from config)."""
    a = costs["actions"]
    return {"A1_allow_cod": 1 - a["A1_allow_cod"]["accept_rate"],
            "A2_confirmation": 1 - a["A2_confirmation"]["accept_rate"],
            "A3_upi_discount": a["A3_upi_discount"]["abandon_rate"],
            "A4_partial_advance": 1 - a["A4_partial_advance"]["accept_rate"],
            "A5_prepaid_only": 1 - a["A5_prepaid_only"]["accept_rate"]}


def expected_profit(p_cod, p_prepaid, eco, costs):
    """p_cod, p_prepaid: arrays (one per order). eco: order_economics(). Returns DataFrame orders x 5 actions (Rs)."""
    a = costs["actions"]
    p, q = np.asarray(p_cod, float), np.asarray(p_prepaid, float)
    out = pd.DataFrame(index=eco.index)
    a1 = a["A1_allow_cod"]
    out["A1_allow_cod"] = a1["accept_rate"] * _cod_branch(p * a1["rto_multiplier"], eco) - a1["extra_cost"]
    a2 = a["A2_confirmation"]
    out["A2_confirmation"] = a2["accept_rate"] * _cod_branch(np.clip(p * a2["rto_multiplier"], 0, 1), eco) - a2["extra_cost"]
    a3 = a["A3_upi_discount"]
    out["A3_upi_discount"] = (a3["switch_to_prepaid_rate"] * (_prepaid_branch(q, eco) - a3["discount"])
                              + a3["stay_cod_rate"] * _cod_branch(p, eco))
    a4 = a["A4_partial_advance"]
    p4 = np.clip(p * a4["rto_multiplier"], 0, 1)
    fee4 = a4["upi_fee_rate"] * a4["advance"]
    kept = a4["advance"] if a4["advance_kept_on_rto"] else 0
    out["A4_partial_advance"] = a4["accept_rate"] * (
        (1 - p4) * (eco.margin_profit - eco.cod_fee - fee4) - p4 * (eco.rto_loss - kept + fee4))
    a5 = a["A5_prepaid_only"]
    out["A5_prepaid_only"] = a5["accept_rate"] * _prepaid_branch(q, eco)
    lost = costs.get("lost_customer", {}).get("cost_per_abandon", 0)
    for action, rate in abandon_rates(costs).items():
        out[action] -= rate * lost
    return out


def decide(p_cod, p_prepaid, eco, costs):
    """Best action per order + its expected profit and the gain over allowing COD."""
    ep = expected_profit(p_cod, p_prepaid, eco, costs)
    best = ep.idxmax(axis=1)
    return pd.DataFrame({"action": best, "expected_profit": ep.max(axis=1),
                         "gain_vs_cod": ep.max(axis=1) - ep["A1_allow_cod"]}, index=eco.index).join(ep.add_prefix("ep_"))