"""Step 5 of the generator: create orders.

Each customer places orders between their account date (or the period start)
and the period end. Orders get a time (realistic hours, festive spikes),
products with real prices, a traffic source, payment method, courier and
nearest warehouse.
"""
import numpy as np
import pandas as pd

from .addresses import _complete, _no_house_number, _junk


def _daily_weights(start, end, windows):
    days = pd.date_range(start, end, freq="D")
    w = np.ones(len(days))
    for win in windows:
        m = (days >= pd.Timestamp(win["start"])) & (days <= pd.Timestamp(win["end"]))
        w[m] *= win["volume"]
    return days, np.cumsum(w) / w.sum()


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _choice_by_type(rng, types, base, tilt):
    names = list(base)
    out = np.empty(len(types), dtype=object)
    for t in np.unique(types):
        p = np.array([base[k] * tilt.get(t, {}).get(k, 1.0) for k in names])
        m = types == t
        out[m] = rng.choice(names, size=m.sum(), p=p / p.sum())
    return out


def make_orders(customers, addresses, products, cfg, period, rng):
    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"]) + pd.Timedelta(hours=23, minutes=59)

    # 1. How many orders each customer plans (fewer if they join late)
    active_from = customers["account_created"].clip(lower=start)
    frac = ((end - active_from) / (end - start)).clip(0, 1).to_numpy()
    extra = rng.binomial(customers["planned_orders"].to_numpy() - 1, frac)
    n_orders = 1 + extra
    cust_idx = np.repeat(np.arange(len(customers)), n_orders)
    c = customers.iloc[cust_idx].reset_index(drop=True)
    ctype = c["hidden_type"].to_numpy()
    n = len(c)

    # 2. Order date and hour.
    #    New accounts place their first order within a few days of signing up;
    #    older accounts' first order falls anywhere in the period (more in festive windows).
    days, cum = _daily_weights(start, end.normalize(), cfg["festive_windows"])

    def weighted_day(lo_day):
        lo = np.searchsorted(days, lo_day)
        lo_cum = np.where(lo > 0, cum[np.maximum(lo - 1, 0)], 0.0)
        u = lo_cum + rng.random(len(lo_day)) * (1 - lo_cum)
        return days[np.minimum(np.searchsorted(cum, u), len(days) - 1)]

    created = customers["account_created"]
    is_new = (created >= start).to_numpy()
    first_day = np.where(
        is_new,
        (created + pd.to_timedelta(rng.exponential(2.0, len(customers)), unit="D")).dt.normalize().clip(upper=end.normalize()),
        weighted_day(np.full(len(customers), start.normalize(), dtype="datetime64[ns]")),
    )
    first_day = pd.to_datetime(first_day)

    # Repeat orders follow the previous one after a random gap. The gap is measured in
    # "festive-weighted" time, so more repeat orders land in festive windows.
    # Orders whose gap runs past the period end never happen (the customer didn't return in time).
    is_first = np.r_[True, cust_idx[1:] != cust_idx[:-1]]
    u_first = cum[np.searchsorted(days, first_day.to_numpy())]
    gap_days = np.array([cfg["repeat_gap_days"].get(t, cfg["repeat_gap_days"]["default"]) for t in ctype])
    gap_u = rng.exponential(gap_days / len(days))   # days -> share of the period
    gap_u[is_first] = 0.0
    group_start = np.flatnonzero(is_first)
    seg = np.repeat(np.arange(len(group_start)), np.diff(np.r_[group_start, n]))
    u = u_first[seg] + (np.cumsum(gap_u) - np.cumsum(gap_u)[group_start][seg])
    keep = u <= 1.0
    day = days.to_numpy()[np.minimum(np.searchsorted(cum, np.minimum(u, 1.0)), len(days) - 1)]
    day[is_first] = first_day.to_numpy()

    # drop orders that would fall after the period end
    c, ctype, cust_idx, day = c[keep].reset_index(drop=True), ctype[keep], cust_idx[keep], day[keep]
    n = len(c)

    hw = np.array(cfg["hour_weights"], dtype=float)
    hour = np.empty(n, dtype=int)
    for t in np.unique(ctype):
        w = hw.copy()
        w[0:5] *= cfg["night_boost_by_type"].get(t, 1.0)
        m = ctype == t
        hour[m] = rng.choice(24, size=m.sum(), p=w / w.sum())
    order_ts = (pd.to_datetime(day) + pd.to_timedelta(hour, unit="h")
                + pd.to_timedelta(rng.integers(0, 60, n), unit="m"))
    # never before the account existed, never after the period
    order_ts = np.maximum(order_ts, (c["account_created"] + pd.Timedelta(minutes=5)).to_numpy())
    order_ts = pd.to_datetime(np.minimum(order_ts, end.to_datetime64()))

    # 3. Products: category, number of items, real prices
    cats = list(cfg["category_mix"])
    category = rng.choice(cats, size=n, p=list(cfg["category_mix"].values()))
    k_items = rng.choice([1, 2, 3, 4], size=n, p=list(cfg["num_items_mix"].values()))
    multi_size = ((np.isin(category, ["fashion", "footwear"])) & (k_items > 1)
                  & (rng.random(n) < cfg["multi_size_rate"]))

    by_cat = {cat: products[products["category"] == cat].reset_index(drop=True) for cat in cats}
    first_pid = np.empty(n, dtype=object)
    value = np.zeros(n)
    discount = np.zeros(n)
    for cat in cats:
        m = np.flatnonzero(category == cat)
        pc = by_cat[cat]
        picks = rng.integers(0, len(pc), size=(len(m), 4))
        prices = pc["price"].to_numpy()[picks]
        discs = pc["discount_pct"].to_numpy()[picks]
        k = k_items[m]
        same = multi_size[m]
        prices[same, 1:] = prices[same, :1]          # several sizes of one item
        mask = np.arange(4)[None, :] < k[:, None]
        value[m] = (prices * mask).sum(axis=1)
        discount[m] = (discs * mask).sum(axis=1) / k
        first_pid[m] = pc["pid"].to_numpy()[picks[:, 0]]

    # 4. Traffic source, payment, coupon
    utm = _choice_by_type(rng, ctype, cfg["utm_mix"], cfg["utm_tilt_by_type"])
    cod_p = np.array([cfg["cod_rate_by_tier"][t] for t in c["tier"]])
    for t, p in cfg["cod_rate_override_by_type"].items():
        cod_p[ctype == t] = np.maximum(cod_p[ctype == t], p)
    payment = np.where(rng.random(n) < cod_p, "COD", "PREPAID")
    coupon = rng.random(n) < cfg["coupon_rate"]

    # 5. Address: the customer's usual address, or a newly typed one for this order.
    #    The model never gets an "address changed" flag: it must compare addresses itself.
    addr = addresses.set_index("customer_id").loc[c["customer_id"]].reset_index()
    ch_p = np.array([cfg["address_change_rate"].get(t, cfg["address_change_rate"]["default"]) for t in ctype])
    address_changed = rng.random(n) < ch_p
    address_text = addr["address"].to_numpy().copy()
    address_type = addr["address_type"].to_numpy().copy()

    idx = np.flatnonzero(address_changed)
    mix = cfg["changed_address_mix"]
    p = np.tile([mix["complete"], mix["no_house_number"], mix["junk"]], (len(idx), 1))
    p[:, 2] *= np.array([cfg["changed_address_junk_multiplier"].get(t, 1.0) for t in ctype[idx]])
    p /= p.sum(axis=1, keepdims=True)
    u = rng.random(len(idx))
    new_kind = np.where(u < p[:, 0], "complete", np.where(u < p[:, 0] + p[:, 1], "no_house_number", "junk"))
    hing = rng.random(len(idx)) < cfg["changed_address_hinglish_rate"]
    for k in ("complete", "no_house_number", "junk"):
        m = new_kind == k
        if not m.any():
            continue
        if k == "complete":
            txt = _complete(rng, m.sum(), hing[m])
        elif k == "no_house_number":
            txt = _no_house_number(rng, m.sum(), hing[m])
        else:
            txt = _junk(rng, m.sum(), 0.3)
        address_text[idx[m]] = txt
        address_type[idx[m]] = k

    # 6. Courier and nearest warehouse
    courier = rng.choice(list(cfg["couriers"]), size=n, p=list(cfg["couriers"].values()))
    wh_names = list(cfg["warehouses"])
    dists = np.column_stack([_haversine_km(c["lat"], c["lon"], la, lo_) for la, lo_ in cfg["warehouses"].values()])
    nearest = dists.argmin(axis=1)
    distance = dists[np.arange(n), nearest]
    promised_days = 2 + np.round(distance / 600).astype(int) + (c["tier"].to_numpy() == 3)

    orders = pd.DataFrame({
        "customer_id": c["customer_id"],
        "order_ts": order_ts,
        "category": category,
        "first_item_id": first_pid,
        "num_items": k_items,
        "multi_size": multi_size.astype(int),
        "order_value": value.round(0),
        "discount_pct": discount.round(2),
        "coupon_used": coupon.astype(int),
        "utm_source": utm,
        "payment_method": payment,
        "payment_method": payment,
        "address": address_text,
        "address_type": address_type,          # hidden: type of THIS order's address
        "typed_pincode": addr["typed_pincode"],
        "address_changed": address_changed.astype(int),
        "typed_pincode": addr["typed_pincode"],
        "address_changed": address_changed.astype(int),
        "courier": courier,
        "warehouse": np.array(wh_names)[nearest],
        "distance_km": distance.round(0),
        "promised_days": promised_days,
    })

    # 7. Duplicate orders: same items again within 0-30 minutes (mostly multi-app customers)
    dup_p = np.array([cfg["duplicate_order_rate"].get(t, 0.0) for t in ctype])
    dup = orders[rng.random(n) < dup_p].copy()
    dup["order_ts"] = dup["order_ts"] + pd.to_timedelta(rng.integers(0, 31, len(dup)), unit="m")
    dup["order_ts"] = dup["order_ts"].clip(upper=end)
    dup["is_duplicate"] = 1
    orders["is_duplicate"] = 0
    orders = pd.concat([orders, dup], ignore_index=True)

    orders = orders.sort_values("order_ts", kind="stable").reset_index(drop=True)
    orders.insert(0, "order_id", [f"O{i:08d}" for i in range(len(orders))])
    return orders