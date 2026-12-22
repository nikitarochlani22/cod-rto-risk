"""Step 3 of the generator: create customers.

Each customer gets a home pincode (which sets tier, urban, coordinates),
a hidden type the model never sees, an account creation date, a device,
and a planned number of orders.
"""
import numpy as np
import pandas as pd


def _pick_home_pincodes(pincodes, n, cfg, rng):
    pins = pincodes.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    weight = pins["n_offices"] * np.where(pins["urban"] == 1, cfg["urban_weight"], 1.0)

    tier_mix = {int(k): v for k, v in cfg["tier_mix"].items()}
    tiers = rng.choice(list(tier_mix), size=n, p=list(tier_mix.values()))

    chosen = np.empty(n, dtype=int)
    for t in tier_mix:
        idx = np.flatnonzero(pins["tier"] == t)
        w = weight.iloc[idx].to_numpy()
        mask = tiers == t
        chosen[mask] = rng.choice(idx, size=mask.sum(), p=w / w.sum())
    return pins.iloc[chosen].reset_index(drop=True)


def _pick_types(tiers, cfg, rng):
    names = list(cfg["types"])
    base = np.array([cfg["types"][k] for k in names])
    out = np.empty(len(tiers), dtype=object)
    for t in np.unique(tiers):
        probs = base.copy()
        for i, name in enumerate(names):
            probs[i] *= cfg.get("type_tier_tilt", {}).get(name, {}).get(t, 1.0)
        probs /= probs.sum()
        mask = tiers == t
        out[mask] = rng.choice(names, size=mask.sum(), p=probs)
    return out


def _assign_devices(types, cfg, rng):
    n = len(types)
    share_p = np.array([cfg["device_share_rate"][t] for t in types])
    shares = rng.random(n) < share_p
    device = np.array([f"D{i:07d}" for i in range(n)], dtype=object)
    k = int(shares.sum())
    if k:
        pool = [f"S{i:06d}" for i in range(max(1, k // 3))]   # about 3 accounts per shared device
        device[shares] = rng.choice(pool, size=k)
    return device, shares.astype(int)


def make_customers(pincodes, cfg, period, rng):
    """Return one row per customer."""
    n = cfg["n"]
    home = _pick_home_pincodes(pincodes, n, cfg, rng)
    types = _pick_types(home["tier"].to_numpy(), cfg, rng)

    start, end = pd.Timestamp(period["start"]), pd.Timestamp(period["end"])
    existing_p = np.array([cfg.get("existing_account_share_by_type", {}).get(t, cfg["existing_account_share"])
                           for t in types])
    existing = rng.random(n) < existing_p
    days_before = rng.uniform(1, 365 * cfg["existing_account_max_years"], n)
    days_into = rng.uniform(0, (end - start).days, n)
    created = np.where(existing,
                       start - pd.to_timedelta(days_before, unit="D"),
                       start + pd.to_timedelta(days_into, unit="D"))

    device, shared_device = _assign_devices(types, cfg, rng)
    guest = rng.random(n) < np.array([cfg["guest_checkout_rate"][t] for t in types])
    extra = rng.poisson([cfg["extra_orders_mean"][t] for t in types])

    return pd.DataFrame({
        "customer_id": [f"C{i:07d}" for i in range(n)],
        "hidden_type": types,
        "home_pincode": home["pincode"],
        "district": home["district"],
        "state": home["state"],
        "tier": home["tier"],
        "urban": home["urban"],
        "deliverable": home["deliverable"],
        "lat": home["lat"],
        "lon": home["lon"],
        "account_created": pd.to_datetime(created).floor("min"),
        "device_id": device,
        "shared_device": shared_device,
        "guest_checkout": guest.astype(int),
        "phone_valid": (rng.random(n) >= cfg["invalid_phone_rate"]).astype(int),
        "planned_orders": 1 + extra,
    })