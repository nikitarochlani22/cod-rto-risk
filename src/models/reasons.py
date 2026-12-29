"""Reason codes: why did the model give this order its risk score?

For logistic regression the explanation is EXACT (no approximation needed):
    logit(order) = base + sum of feature contributions
    contribution of a feature = sum over its model columns of  weight x (value - train average)
So each contribution says how much that feature pushed this order's risk above (+) or below (-)
an average order. Features are then added up into ~12 readable reason groups, and the biggest
positive groups become the order's reason codes, worded with the order's own values.
"""
import numpy as np
import pandas as pd

GROUPS = {
    "Product category": ["category"],
    "Basket": ["log_order_value", "num_items", "multi_size"],
    "Delivery area": ["tier", "urban", "distance_km", "dist_rto_rate_smooth", "pin_rto_rate_smooth",
                      "pin_known_outcomes", "courier_tier_rto_rate_smooth", "promised_days"],
    "Courier in this area": ["courier", "courier_pin_rto_rate_smooth"],
    "Address quality": ["addr_len", "addr_n_words", "addr_has_number", "addr_digit_ratio", "addr_short",
                        "addr_junk_word", "addr_keyboard_mash", "addr_has_landmark", "addr_has_house_marker",
                        "addr_hinglish"],
    "Account": ["log_account_age_days", "new_account_30d", "guest_checkout", "phone_valid"],
    "Rapid repeat orders": ["orders_last_24h", "log_mins_since_prev_device_order", "log_mins_since_prev_order"],
    "Shared device": ["accounts_on_device_total", "accounts_on_device_7d"],
    "Changing addresses": ["addr_changed_vs_prev", "cust_distinct_addresses"],
    "Customer's past orders": ["cust_prior_orders", "cust_known_outcomes", "cust_known_rtos", "cust_rto_rate_smooth"],
    "Traffic source": ["utm_source"],
    "Order time": ["night_1_4", "hour"],
}
FEATURE_GROUP = {f: g for g, fs in GROUPS.items() for f in fs}


def _phrase(feature, row):
    """Plain-language wording for one feature, using the order's own value."""
    v = row[feature]
    days = lambda x: np.expm1(float(x))
    flags = {  # binary features: (wording when 1, wording when 0)
        "multi_size": ("same item in several sizes", "single size"),
        "urban": ("urban area", "non-urban area"),
        "addr_has_number": ("address has a house/flat number", "no house or flat number in address"),
        "addr_short": ("very short address", "address is not too short"),
        "addr_junk_word": ("address contains junk words (test, xyz, ...)", "no junk words in address"),
        "addr_keyboard_mash": ("address looks like random typing", "address looks real"),
        "addr_has_landmark": ("address uses a landmark", "no landmark in address"),
        "addr_has_house_marker": ("address has a house/flat marker", "no house/flat marker in address"),
        "addr_hinglish": ("Hinglish address", "English address"),
        "new_account_30d": ("account created in the last 30 days", "account older than 30 days"),
        "guest_checkout": ("guest checkout (no account)", "logged-in account"),
        "phone_valid": ("valid phone number", "phone number looks invalid"),
        "night_1_4": ("ordered between 1 and 4 am", "not a late-night order"),
        "addr_changed_vs_prev": ("different address from last order", "same address as last order"),
    }
    if feature in flags:
        return flags[feature][0 if v == 1 else 1]
    text = {
        "category": lambda v: f"{v} item",
        "log_order_value": lambda v: f"order value Rs {np.expm1(v):,.0f}",
        "num_items": lambda v: f"{int(v)} items in basket",
        "tier": lambda v: f"tier-{int(v)} city",
        "promised_days": lambda v: f"delivery promised in {int(v)} days",
        "distance_km": lambda v: f"{v:,.0f} km from warehouse",
        "dist_rto_rate_smooth": lambda v: f"district returns {v:.0%} of COD orders",
        "pin_rto_rate_smooth": lambda v: f"pincode returns {v:.0%} of COD orders",
        "pin_known_outcomes": lambda v: f"{int(v)} known deliveries in this pincode",
        "courier_tier_rto_rate_smooth": lambda v: f"courier returns {v:.0%} in this city tier",
        "courier": lambda v: f"courier {v}",
        "courier_pin_rto_rate_smooth": lambda v: f"courier returns {v:.0%} in this pincode",
        "addr_len": lambda v: f"address is {int(v)} characters long",
        "addr_n_words": lambda v: f"address has {int(v)} words",
        "addr_digit_ratio": lambda v: f"{v:.0%} of address characters are digits",
        "log_account_age_days": lambda v: f"account is {days(v):,.0f} days old",
        "orders_last_24h": lambda v: f"{int(v)} orders in the last 24 hours",
        "log_mins_since_prev_device_order": lambda v: f"previous order from this device {days(v):,.0f} min earlier",
        "log_mins_since_prev_order": lambda v: f"previous order {days(v):,.0f} min earlier",
        "accounts_on_device_total": lambda v: f"{int(v)} accounts have used this device",
        "accounts_on_device_7d": lambda v: f"{int(v)} accounts used this device in 7 days",
        "cust_distinct_addresses": lambda v: f"{int(v)} different addresses used",
        "cust_prior_orders": lambda v: "first order from this customer" if v == 0 else f"{int(v)} earlier orders",
        "cust_known_outcomes": lambda v: f"{int(v)} earlier orders with known outcome",
        "cust_known_rtos": lambda v: f"{int(v)} earlier orders returned (RTO)",
        "cust_rto_rate_smooth": lambda v: f"customer's past return rate {v:.0%}",
        "utm_source": lambda v: f"came from {v}",
        "hour": lambda v: f"ordered at {int(v)}:00",
    }
    if feature not in text:
        return feature
    return text[feature](v if feature in ("category", "utm_source", "courier") else float(v))


def lr_contributions(model, X):
    """Exact per-feature logit contributions for a fitted make_lr_model pipeline.
    Returns (contributions DataFrame [orders x features], base logit). base + row sum = model logit."""
    prep, clf = model[0], model[-1]
    Z = prep.transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    mean = model.train_mean_ if hasattr(model, "train_mean_") else Z.mean(axis=0)
    w = clf.coef_.ravel()
    names = prep.get_feature_names_out()
    inputs = [c for name, t, cols in prep.transformers_ if name != "remainder" and t != "drop" for c in cols]
    owner = []
    for n in names:
        raw = n.split("__", 1)[1]
        owner.append(max((f for f in inputs if raw == f or raw.startswith(f + "_")), key=len))
    col_contrib = (Z - mean) * w
    contrib = pd.DataFrame(col_contrib, index=X.index).T.groupby(np.array(owner)).sum().T
    base = clf.intercept_[0] + float(mean @ w)
    return contrib, base


def remember_train_mean(model, X_train):
    """Store the training average of every model column, so contributions mean 'vs an average TRAIN order'."""
    Z = model[0].transform(X_train)
    model.train_mean_ = np.asarray(Z.mean(axis=0)).ravel()
    return model


def group(contrib):
    """Add feature contributions into reason groups."""
    return contrib.T.groupby(contrib.columns.map(FEATURE_GROUP)).sum().T


def reason_codes(model, X, top=3, min_logit=0.10):
    """For each order: risk, up to `top` reasons that raise risk and the strongest one that lowers it.
    A reason must add at least `min_logit` (about +2 percentage points at 25% risk)."""
    contrib, base = lr_contributions(model, X)
    grp = group(contrib)
    p = model.predict_proba(X)[:, 1]
    out = []
    for i, idx in enumerate(X.index):
        g, c, row = grp.loc[idx], contrib.loc[idx], X.loc[idx]
        up = g[g >= min_logit].sort_values(ascending=False).head(top)
        down = g[g <= -min_logit].sort_values().head(1)
        def words(group_name, sign):
            feats = [f for f in GROUPS[group_name] if f in c.index]
            best = (c[feats] * sign).idxmax()          # the feature pushing hardest in that direction
            return f"{group_name}: {_phrase(best, row)}"
        out.append({"risk": p[i],
                    "raises_risk": [words(n, +1) for n in up.index],
                    "lowers_risk": [words(n, -1) for n in down.index]})
    return pd.DataFrame(out, index=X.index)