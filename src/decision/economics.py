"""Per-order money: what one order earns if delivered and costs if it comes back (RTO).

All amounts come from config/costs.yaml (assumptions, tested in the sensitivity analysis).
Notation for one order with value V:
    goods cost        C = V x (1 - margin)
    delivered profit  = margin x V - forward shipping - payment fee
    RTO loss          = forward + return shipping + handling
                        + damage rate(category) x C + days stuck x daily holding rate x C
An order that is abandoned earns 0 and costs 0 (nothing is shipped).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_costs(path=ROOT / "config" / "costs.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def order_economics(orders, costs):
    """orders: DataFrame with order_value and category. Returns one row per order (same index):
    margin_profit, rto_loss, cod_fee, upi_fee_rate."""
    V = orders["order_value"].astype(float).to_numpy()
    m = costs["margin"]["gross_margin_rate"]
    ship, rto = costs["shipping"], costs["rto"]
    goods = V * (1 - m)
    damage = orders["category"].astype(str).map(rto["damage_rate_by_category"]).fillna(
        np.mean(list(rto["damage_rate_by_category"].values()))).to_numpy()
    hold = rto["blocked_inventory"]["days_stuck"] * rto["blocked_inventory"]["daily_holding_rate"]
    return pd.DataFrame({
        "order_value": V,
        "margin_profit": m * V - ship["forward"],                                   # before payment fees
        "rto_loss": ship["forward"] + rto["return_shipping"] + rto["handling_repack"] + (damage + hold) * goods,
        "cod_fee": float(ship["cod_fee"]),
        "upi_fee_rate": float(costs["actions"]["A4_partial_advance"]["upi_fee_rate"]),
    }, index=orders.index)