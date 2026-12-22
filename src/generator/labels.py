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
    o = orders.merge(customers[["customer_id", "hidden_type", "tier", "home_pincode", "shared_device",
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

    is_cod = (o["payment_method"] == "COD").to_numpy()
    b0_cod = _solve_intercept(x[is_cod], cfg["target_cod_rto"])
    b0_pre = _solve_intercept(xp[~is_cod], cfg["target_prepaid_rto"])
    logit = np.where(is_cod, b0_cod + x, b0_pre + xp)
    p_true = 1 / (1 + np.exp(-logit))
    is_rto = (rng.random(n) < p_true).astype(int)

    # when the outcome becomes known
    lo, hi = cfg["delivered_extra_days"]
    deliv_days = o["promised_days"] + rng.integers(lo, hi + 1, n)
    r_lo, r_hi = cfg["rto_days"]
    rto_days = rng.integers(r_lo, r_hi + 1, n)
    days = np.where(is_rto == 1, rto_days, deliv_days)
    known_at = o["order_ts"] + pd.to_timedelta(days, unit="D") + pd.to_timedelta(rng.integers(0, 600, n), unit="m")

    snapshot = pd.Timestamp(cfg["snapshot"])
    true_status = np.where(is_rto == 1, "RTO", "DELIVERED")
    status = np.where(known_at > snapshot, "IN_TRANSIT", true_status)

    # post-dispatch details (known only after shipping -> leakage traps, never model inputs)
    pdc = cfg["post_dispatch"]
    attempts = np.where(is_rto == 1,
                        rng.choice([1, 2, 3], size=n, p=pdc["rto_attempts_p"]),
                        rng.choice([1, 2, 3], size=n, p=pdc["delivered_attempts_p"]))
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
    rto_reason = np.where(is_rto == 1, np.array(reasons)[np.minimum(pick, len(reasons) - 1)], None)
    pending = status == "IN_TRANSIT"
    attempts = np.where(pending, np.nan, attempts)
    rto_reason = np.where(pending, None, rto_reason)

    labels = pd.DataFrame({
        "order_id": o["order_id"],
        "p_true": p_true.round(4),
        "is_rto_true": is_rto,
        "true_status": true_status,
        "outcome_known_at": known_at,
        "final_status": status,            # what the platform sees at the snapshot
        "delivery_attempts": attempts,     # post-dispatch (leakage trap)
        "rto_reason": rto_reason,          # post-dispatch (leakage trap)
    })
    info = {"b0_cod": round(b0_cod, 3), "b0_prepaid": round(b0_pre, 3)}
    return labels, info