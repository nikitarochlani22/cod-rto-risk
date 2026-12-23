"""Step 6 of the generator: decide each order's true outcome (DELIVERED or RTO).

The true RTO probability is a logistic formula of documented effects
(config: labels.odds_ratios). Some inputs are hidden from the model
(customer type, address type, pincode effect, noise), so even a perfect
model cannot reach AUC 1.0. The oracle file keeps p_true and the true label.
"""
import numpy as np
import pandas as pd


def _solve_intercept(logit_wo_b0, target):
    """Find b0 so that the mean of sigmoid(b0 + x) equals target (bisection)."""
    lo, hi = -15.0, 10.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if (1 / (1 + np.exp(-(mid + logit_wo_b0)))).mean() > target:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def make_labels(orders, customers, addresses, cfg, night_cfg, festive_windows, rng):
    o = orders.merge(customers[["customer_id", "hidden_type", "tier", "home_pincode", "district","shared_device",
                                "guest_checkout", "phone_valid", "account_created"]],
                     on="customer_id", how="left")
    o = o.merge(addresses[["customer_id", "pincode_typo"]], on="customer_id", how="left")
    n = len(o)
    OR = cfg["odds_ratios"]
    ln = np.log

    # hidden per-pincode and per courier x pincode risk (fixed for the whole period)
    pins = o["home_pincode"].unique()
    pin_eff = pd.Series(rng.normal(0, cfg["pincode_effect_sd"], len(pins)), index=pins)
    cp = (o["courier"] + "|" + o["home_pincode"]).unique()
    dists = o["district"].unique()
    dist_eff = pd.Series(rng.normal(0, cfg["district_effect_sd"], len(dists)), index=dists)
    cp_eff = pd.Series(rng.normal(0, cfg["courier_pincode_effect_sd"], len(cp)), index=cp)

    hour = o["order_ts"].dt.hour
    day = o["order_ts"].dt.normalize()
    festive = np.zeros(n, dtype=bool)
    for w in festive_windows:
        festive |= (day >= pd.Timestamp(w["start"])) & (day <= pd.Timestamp(w["end"]))
    night = hour.isin(night_cfg["hours"]).to_numpy()
    new_acct = ((o["order_ts"] - o["account_created"]) < pd.Timedelta(days=30)).to_numpy()

    x = np.zeros(n)
    x += ln(o["hidden_type"].map(OR["hidden_type"])).to_numpy()
    x += ln(o["address_type"].map(OR["address_type"])).to_numpy()
    x += ln(o["tier"].map(OR["tier"])).to_numpy()
    x += ln(OR["no_house_x_tier3"]) * ((o["address_type"] == "no_house_number") & (o["tier"] == 3)).to_numpy()
    x += ln(o["category"].map(OR["category"])).to_numpy()
    x += ln(o["utm_source"].map(OR["utm_source"])).to_numpy()
    x += ln(o["courier"].map(OR["courier"])).to_numpy()
    x += ln(OR["night_order"]) * night
    x += ln(OR["multi_size"]) * o["multi_size"].to_numpy()
    x += ln(OR["address_changed"]) * o["address_changed"].to_numpy()
    x += ln(OR["pincode_typo"]) * o["pincode_typo"].astype(int).to_numpy()
    x += ln(OR["duplicate_order"]) * o["is_duplicate"].to_numpy()
    x += ln(OR["invalid_phone"]) * (~o["phone_valid"].astype(bool)).to_numpy()
    x += ln(OR["shared_device"]) * o["shared_device"].astype(int).to_numpy()
    x += ln(OR["guest_checkout"]) * o["guest_checkout"].astype(int).to_numpy()
    x += ln(OR["new_account_30d"]) * new_acct
    x += ln(OR["festive"]) * festive
    x += ln(OR["coupon_used"]) * o["coupon_used"].to_numpy()
    x += ln(OR["high_discount_60"]) * (o["discount_pct"] >= 0.60).to_numpy()
    x += ln(OR["per_promised_day"]) * (o["promised_days"] - 2).clip(lower=0).to_numpy()
    x += ln(OR["per_doubling_value"]) * np.log2((o["order_value"] / 1000).clip(lower=1)).to_numpy()
    x += o["home_pincode"].map(pin_eff).to_numpy()
    x += o["district"].map(dist_eff).to_numpy()
    x += (o["courier"] + "|" + o["home_pincode"]).map(cp_eff).to_numpy()
    x += rng.normal(0, cfg["order_noise_sd"], n)

    # drift: from drift.start, Meta ads traffic and one courier's tier-3 deliveries get worse
    dr = cfg["drift"]
    late = (o["order_ts"] >= pd.Timestamp(dr["start"])).to_numpy()
    x += (ln(dr["meta_ads_odds_ratio"]) - ln(OR["utm_source"]["meta_ads"])) * (late & (o["utm_source"] == "meta_ads").to_numpy())
    x += ln(dr["courier_tier3_multiplier"]) * (late & (o["courier"] == dr["courier"]).to_numpy() & (o["tier"] == 3).to_numpy())

    # prepaid orders: only delivery problems matter
    pOR = cfg["prepaid_odds_ratios"]
    xp = (ln(pOR["junk"]) * (o["address_type"] == "junk").to_numpy()
          + ln(pOR["pincode_typo"]) * o["pincode_typo"].astype(int).to_numpy()
          + ln(pOR["tier3"]) * (o["tier"] == 3).to_numpy()
          + o["home_pincode"].map(pin_eff).to_numpy())

    # --- potential outcomes: what WOULD happen under COD and under prepaid.
    #     One shared random number u per order, so the two outcomes are consistent
    #     (an order that is delivered as COD is also delivered as prepaid).
    is_cod = (o["payment_method"] == "COD").to_numpy()
    b0_cod = _solve_intercept(x[is_cod], cfg["target_cod_rto"])
    b0_pre = _solve_intercept(xp[~is_cod], cfg["target_prepaid_rto"])
    p_cod = 1 / (1 + np.exp(-(b0_cod + x)))
    p_pre = 1 / (1 + np.exp(-(b0_pre + xp)))
    u = rng.random(n)

    # timing and post-dispatch details for both possible outcomes (drawn once)
    lo, hi = cfg["delivered_extra_days"]
    deliv_days = o["promised_days"] + rng.integers(lo, hi + 1, n)
    r_lo, r_hi = cfg["rto_days"]
    rto_days = rng.integers(r_lo, r_hi + 1, n)
    extra_min = pd.to_timedelta(rng.integers(0, 600, n), unit="m")

    pdc = cfg["post_dispatch"]
    att_rto = rng.choice([1, 2, 3], size=n, p=pdc["rto_attempts_p"])
    att_del = rng.choice([1, 2, 3], size=n, p=pdc["delivered_attempts_p"])
    reasons = list(pdc["rto_reason_weights"])
    W = np.tile([pdc["rto_reason_weights"][r] for r in reasons], (n, 1))
    cond = {"junk_address": (o["address_type"] == "junk").to_numpy(),
            "no_house_number": (o["address_type"] == "no_house_number").to_numpy(),
            "invalid_phone": (~o["phone_valid"].astype(bool)).to_numpy(),
            "pincode_typo": o["pincode_typo"].astype(bool).to_numpy(),
            "prank": (o["hidden_type"] == "prank").to_numpy()}
    for name, boosts in pdc["reason_boosts"].items():
        for r, mult in boosts.items():
            W[cond[name], reasons.index(r)] *= mult
    W /= W.sum(axis=1, keepdims=True)
    pick = (rng.random(n)[:, None] > np.cumsum(W, axis=1)).sum(axis=1)

    labels = pd.DataFrame({
        "order_id": o["order_id"],
        "p_cod": p_cod.round(4),                     # true RTO probability if paid by COD
        "p_prepaid": p_pre.round(4),                 # true RTO probability if prepaid
        "rto_if_cod": (u < p_cod).astype(int),
        "rto_if_prepaid": (u < p_pre).astype(int),
        "known_if_rto": o["order_ts"] + pd.to_timedelta(rto_days, unit="D") + extra_min,
        "known_if_delivered": o["order_ts"] + pd.to_timedelta(deliv_days, unit="D") + extra_min,
        "attempts_if_rto": att_rto,
        "attempts_if_delivered": att_del,
        "reason_if_rto": np.array(reasons)[np.minimum(pick, len(reasons) - 1)],
    })
    labels = realize(labels, o["payment_method"].to_numpy(), cfg["snapshot"])
    info = {"b0_cod": round(b0_cod, 3), "b0_prepaid": round(b0_pre, 3)}
    return labels, info


def realize(labels, payment_method, snapshot):
    """Fill in the actual outcome for the payment method the order really used.

    Called once by make_labels, and again by the past policy after it forces
    some COD orders to prepaid.
    """
    lab = labels.copy()
    is_cod = np.asarray(payment_method) == "COD"
    is_rto = np.where(is_cod, lab["rto_if_cod"], lab["rto_if_prepaid"])
    lab["p_true"] = np.where(is_cod, lab["p_cod"], lab["p_prepaid"])
    lab["is_rto_true"] = is_rto
    lab["true_status"] = np.where(is_rto == 1, "RTO", "DELIVERED")
    lab["outcome_known_at"] = lab["known_if_rto"].where(is_rto == 1, lab["known_if_delivered"])
    pending = (lab["outcome_known_at"] > pd.Timestamp(snapshot)).to_numpy()
    lab["final_status"] = np.where(pending, "IN_TRANSIT", lab["true_status"])
    attempts = np.where(is_rto == 1, lab["attempts_if_rto"], lab["attempts_if_delivered"]).astype(float)
    lab["delivery_attempts"] = np.where(pending, np.nan, attempts)                     # post-dispatch (leakage trap)
    lab["rto_reason"] = np.where((is_rto == 1) & ~pending, lab["reason_if_rto"], None)  # post-dispatch (leakage trap)
    return lab