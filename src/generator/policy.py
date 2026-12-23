"""Step 7 of the generator: apply the company's PAST COD-blocking rule.

From past_policy.start, COD is blocked for (a) blacklisted pincodes and
(b) orders above max_cod_value. A blocked customer either pays online
(the order is logged as PREPAID) or abandons (the order is never logged).

Returns:
  logged - what the company's database contains (the model trains on this)
  oracle - every order with its true potential outcomes and policy flags (for audits only)
"""
import numpy as np
import pandas as pd

from .labels import realize


def build_blacklist(orders, labels, cfg):
    """Pincodes with the highest observed COD RTO rate in the learning window."""
    lo, hi = pd.Timestamp(cfg["learn_window"][0]), pd.Timestamp(cfg["learn_window"][1]) + pd.Timedelta(days=1)
    d = orders.merge(labels[["order_id", "is_rto_true", "outcome_known_at"]], on="order_id")
    seen = d[(d["payment_method"] == "COD") & (d["order_ts"] >= lo) & (d["order_ts"] < hi)
             & (d["outcome_known_at"] < pd.Timestamp(cfg["start"]))]          # only outcomes known in time
    stats = seen.groupby("typed_pincode")["is_rto_true"].agg(["size", "mean"])
    stats = stats[stats["size"] >= cfg["min_orders"]]
    n_black = int(round(len(stats) * cfg["blacklist_top_share"]))
    black = stats.sort_values(["mean", "size"], ascending=False).head(n_black)
    return black.rename(columns={"size": "orders_seen", "mean": "rto_seen"})


def apply_past_policy(orders, labels, cfg, snapshot, rng):
    black = build_blacklist(orders, labels, cfg)
    active = (orders["order_ts"] >= pd.Timestamp(cfg["start"])).to_numpy()
    wants_cod = (orders["payment_method"] == "COD").to_numpy()
    in_black = orders["typed_pincode"].isin(black.index).to_numpy()
    high_value = (orders["order_value"] > cfg["max_cod_value"]).to_numpy()

    blocked = active & wants_cod & (in_black | high_value)
    reason = np.where(~blocked, None, np.where(in_black, "blacklist_pincode", "high_value"))
    switched = blocked & (rng.random(len(orders)) < cfg["switch_to_prepaid_rate"])
    abandoned = blocked & ~switched

    actual_payment = np.where(switched, "PREPAID", orders["payment_method"].to_numpy())
    lab = realize(labels, actual_payment, snapshot)

    oracle = orders.merge(lab, on="order_id")
    oracle["intended_payment"] = orders["payment_method"].to_numpy()
    oracle["payment_method"] = actual_payment
    oracle["blocked"] = blocked.astype(int)
    oracle["block_reason"] = reason
    oracle["policy_response"] = np.where(switched, "paid_prepaid", np.where(abandoned, "abandoned", None))
    oracle["logged"] = (~abandoned).astype(int)

    logged = oracle[oracle["logged"] == 1].reset_index(drop=True)
    return logged, oracle, black