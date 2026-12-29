"""Week 4: turn raw logged orders into model features.

Rules
- Point-in-time: a history feature for an order only uses earlier COD orders that had
  MATURED (order time + 16 days, the longest label delay) before this order was placed.
- Built on the full timeline, then filtered by split (so test customers keep their history).
- Never uses post-dispatch columns (delivery_attempts, rto_reason) as inputs.
- The same function is used for training and by the API.
"""
import functools
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]

NUMERIC = [
    "tier", "urban", "distance_km", "promised_days", "log_order_value", "num_items", "multi_size",
    "night_1_4", "hour", "log_account_age_days", "new_account_30d", "guest_checkout", "phone_valid",
    "addr_len", "addr_n_words", "addr_has_number", "addr_digit_ratio", "addr_short", "addr_junk_word",
    "addr_keyboard_mash", "addr_has_landmark", "addr_has_house_marker", "addr_hinglish",
    "log_mins_since_prev_order", "orders_last_24h", "log_mins_since_prev_device_order",
    "accounts_on_device_total", "accounts_on_device_7d", "addr_changed_vs_prev", "cust_distinct_addresses",
    "cust_prior_orders", "cust_known_outcomes", "cust_known_rtos", "cust_rto_rate_smooth",
    "pin_known_outcomes", "pin_rto_rate_smooth", "dist_rto_rate_smooth",
    "courier_pin_rto_rate_smooth", "courier_tier_rto_rate_smooth",
]
CATEGORICAL = ["category", "utm_source", "courier"]
FEATURES = NUMERIC + CATEGORICAL


def load_feature_config():
    with open(ROOT / "config" / "features.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------- address helpers ----------
@functools.lru_cache(maxsize=4)
def _letter_pairs(words):
    """Letter-pair (bigram) model of real names: how often each letter follows another."""
    pairs, starts = {}, {}
    for w in words:
        s = "^" + w + "$"
        for x, y in zip(s, s[1:]):
            pairs[(x, y)] = pairs.get((x, y), 0) + 1
            starts[x] = starts.get(x, 0) + 1
    return pairs, starts


def name_likeness(word, words):
    """Average log-probability of the word's letter pairs under a model of real Indian place names
    and common address words. Real names score about -2 to -3.5; random typing about -4 to -5."""
    pairs, starts = _letter_pairs(words)
    s = "^" + word + "$"
    return float(np.mean([np.log((pairs.get((x, y), 0) + 0.1) / (starts.get(x, 0) + 2.8)) for x, y in zip(s, s[1:])]))


def place_words(pincodes, cfg):
    """Real words to learn from: every district and state name in the pincode reference, plus common address words."""
    names = pd.concat([pincodes["district"], pincodes["state"]]).dropna().astype(str).str.lower()
    words = {w for n in names.unique() for w in re.findall(r"[a-z]+", n) if len(w) >= 3}
    return tuple(sorted(words | set(cfg.get("address_words", []))))


def looks_random(a, words=(), threshold=-3.9):
    """A one-word address of random letters, such as "jhgfetytugj" or "jkxaxb": 5+ letters only, and either
    (a run of 4+ consonants and under 20% vowels) or letter pairs that real place names hardly ever use.
    Added for live traffic; checked to flag none of the generated training addresses."""
    one = a.str.fullmatch(r"[a-z]{5,}")
    run = a.str.contains(r"[bcdfghjklmnpqrstvwxz]{4,}")
    vowels = a.str.count(r"[aeiou]") / a.str.len().clip(lower=1)
    rule = one & run & (vowels < 0.2)
    if words:
        odd = a.where(one, "").map(lambda w: bool(w) and name_likeness(w, words) < threshold)
        rule = rule | (one & odd.astype(bool))
    return rule


# ---------- point-in-time helpers ----------
def known_before(df, key, value=None, mature_days=16):
    """For every order: sum of `value` (default: count) over earlier COD orders with the same key
    that had MATURED before this order was placed.

    An earlier order counts only from (its order time + mature_days). By then its outcome is
    always known (longest delay 15.4 days), and deliveries and RTOs are counted equally.
    Counting outcomes as soon as they are known would favour deliveries (known in ~4 days)
    over RTOs (~11 days) and make every history rate look too safe.
    """
    done = df[(df["payment_method"] == "COD") & df["is_rto"].notna()]
    vals = np.ones(len(done)) if value is None else done[value].to_numpy(float)
    ready = done["order_ts"].to_numpy() + np.timedelta64(mature_days, "D")
    known = pd.DataFrame({"t": ready, "k": done[key].to_numpy(), "v": vals, "q": 0, "row": -1})
    query = pd.DataFrame({"t": df["order_ts"].to_numpy(), "k": df[key].to_numpy(),
                          "v": 0.0, "q": 1, "row": np.arange(len(df))})
    ev = pd.concat([query, known], ignore_index=True)
    ev = ev.sort_values(["t", "q"], ascending=[True, False], kind="stable")   # query before same-time event
    ev["cum"] = ev.groupby("k", sort=False)["v"].cumsum()
    q = ev[ev["q"] == 1]
    out = np.zeros(len(df))
    out[q["row"].to_numpy()] = q["cum"].to_numpy()
    return out


def _smooth(rto, n, prior, k):
    return (rto + k * prior) / (n + k)


def _accounts_on_device_window(df, days):
    """Distinct accounts seen on the device in the last `days` days (including this order)."""
    out = np.ones(len(df), dtype=int)
    multi = df.groupby("device_id")["customer_id"].transform("nunique") > 1
    sub = df[multi]
    win = np.timedelta64(days, "D")
    for _, g in sub.groupby("device_id", sort=False):
        t = g["order_ts"].to_numpy()
        c = g["customer_id"].to_numpy()
        lo = np.searchsorted(t, t - win, side="left")
        out[g.index.to_numpy()] = [len(set(c[a:b + 1])) for a, b in zip(lo, range(len(t)))]
    return out


def _count_in_window(df, key, hours):
    """Orders with the same key in the last `hours` hours (including this order)."""
    codes = pd.factorize(df[key])[0].astype(np.int64)
    secs = (df["order_ts"].astype("int64") // 10**9).to_numpy()
    secs = secs - secs.min()
    big = int(secs.max()) + 10**6
    k = codes * big + secs
    order = np.argsort(k, kind="stable")
    ks = k[order]
    lo = np.searchsorted(ks, ks - hours * 3600, side="left")
    cnt = np.empty(len(df), dtype=int)
    cnt[order] = np.arange(len(df)) - lo + 1
    return cnt


# ---------- main ----------
def build_features(orders, pincodes, cfg=None):
    """orders: logged orders (any subset that is complete up to its last order time)."""
    cfg = cfg or load_feature_config()
    S = cfg["smoothing"]
    df = orders.sort_values("order_ts", kind="stable").reset_index(drop=True).copy()
    ref = pincodes.set_index("pincode")
    f = pd.DataFrame(index=df.index)

    # --- order basics
    df["tier"] = df["typed_pincode"].map(ref["tier"]).fillna(0).astype(int)
    df["district"] = df["typed_pincode"].map(ref["district"]).fillna("UNKNOWN")
    f["tier"] = df["tier"]
    f["urban"] = df["typed_pincode"].map(ref["urban"]).fillna(0).astype(int)
    f["distance_km"] = df["distance_km"]
    f["promised_days"] = df["promised_days"]
    f["log_order_value"] = np.log1p(df["order_value"])
    f["num_items"] = df["num_items"]
    f["multi_size"] = df["multi_size"]
    f["hour"] = df["order_ts"].dt.hour
    f["night_1_4"] = f["hour"].between(1, 4).astype(int)
    age = (df["order_ts"] - df["account_created"]).dt.total_seconds() / 86400
    f["log_account_age_days"] = np.log1p(age.clip(lower=0))
    f["new_account_30d"] = (age < 30).astype(int)
    f["guest_checkout"] = df["guest_checkout"].astype(int)
    f["phone_valid"] = df["phone_valid"].astype(int)
    for c in CATEGORICAL:
        f[c] = df[c].astype(str)

    # --- address text
    a = df["address"].astype(str).str.strip().str.lower()
    f["addr_len"] = a.str.len()
    f["addr_n_words"] = a.str.split().str.len()
    n_digits = a.str.count(r"\d")
    f["addr_has_number"] = (n_digits > 0).astype(int)
    f["addr_digit_ratio"] = n_digits / f["addr_len"].clip(lower=1)
    f["addr_short"] = (f["addr_len"] < cfg["short_address_chars"]).astype(int)
    f["addr_junk_word"] = a.isin(set(cfg["junk_words"])).astype(int)
    random_word = looks_random(a, place_words(pincodes, cfg), cfg.get("random_word_threshold", -3.9))
    f["addr_keyboard_mash"] = ((a.str.contains(cfg["keyboard_patterns"]) & (n_digits == 0)) | random_word).astype(int)
    f["addr_has_landmark"] = a.str.contains(cfg["landmark_pattern"]).astype(int)
    f["addr_has_house_marker"] = a.str.contains(cfg["house_marker_pattern"]).astype(int)
    f["addr_hinglish"] = a.str.contains(cfg["hinglish_pattern"]).astype(int)   # style only

    # --- timing / velocity (uses only earlier orders: always known at checkout)
    prev_c = df.groupby("customer_id")["order_ts"].shift()
    mins_c = (df["order_ts"] - prev_c).dt.total_seconds() / 60
    f["log_mins_since_prev_order"] = np.log1p(mins_c.fillna(1e6))          # 1e6 min ≈ no previous order
    f["orders_last_24h"] = _count_in_window(df, "customer_id", hours=24)
    prev_d = df.groupby("device_id")["order_ts"].shift()
    mins_d = (df["order_ts"] - prev_d).dt.total_seconds() / 60
    f["log_mins_since_prev_device_order"] = np.log1p(mins_d.fillna(1e6))
    first = (~df.duplicated(["device_id", "customer_id"])).astype(int)
    f["accounts_on_device_total"] = first.groupby(df["device_id"]).cumsum()
    f["accounts_on_device_7d"] = _accounts_on_device_window(df, cfg["device_window_days"])

    prev_addr = df.groupby("customer_id")["address"].shift()
    f["addr_changed_vs_prev"] = np.where(prev_addr.isna(), 0, (df["address"] != prev_addr).astype(int))
    newaddr = (~df.duplicated(["customer_id", "address"])).astype(int)
    f["cust_distinct_addresses"] = newaddr.groupby(df["customer_id"]).cumsum()

    # --- history from KNOWN outcomes (point-in-time)
    df["_rto"] = df["is_rto"].fillna(0)
    f["cust_prior_orders"] = df.groupby("customer_id").cumcount()
    m = cfg["mature_days"]
    kb = lambda key, value=None: known_before(df, key, value, m)
    # Priors are FIXED numbers (config), not running averages: a running global or tier rate
    # changes smoothly over time and would act as a hidden clock (adversarial AUC 1.0).
    tier_prior = df["tier"].map(cfg["tier_prior_rto"]).fillna(cfg["industry_prior_rto"]).to_numpy()

    d_n = kb("district"); d_r = kb("district", "_rto")
    dist_rate = _smooth(d_r, d_n, tier_prior, S["district_from_tier"])
    p_n = kb("typed_pincode"); p_r = kb("typed_pincode", "_rto")
    pin_rate = _smooth(p_r, p_n, dist_rate, S["pincode_from_district"])
    df["_cp"] = df["courier"] + "|" + df["typed_pincode"]
    cp_n = kb("_cp"); cp_r = kb("_cp", "_rto")
    df["_ct"] = df["courier"] + "|" + df["tier"].astype(str)
    ct_n = kb("_ct"); ct_r = kb("_ct", "_rto")
    c_n = kb("customer_id"); c_r = kb("customer_id", "_rto")

    f["dist_rto_rate_smooth"] = dist_rate
    f["pin_known_outcomes"] = p_n
    f["pin_rto_rate_smooth"] = pin_rate
    f["courier_pin_rto_rate_smooth"] = _smooth(cp_r, cp_n, pin_rate, S["courier_pincode_from_pincode"])
    f["courier_tier_rto_rate_smooth"] = _smooth(ct_r, ct_n, tier_prior, S["courier_tier_from_tier"])
    f["cust_known_outcomes"] = c_n
    f["cust_known_rtos"] = c_r
    f["cust_rto_rate_smooth"] = _smooth(c_r, c_n, cfg["industry_prior_rto"], S["customer_from_prior"])

    # Anti-clock rules (adversarial check): rates are rounded to 1 percentage point (finer digits are
    # noise that only tracks time), and history counts are capped (they otherwise grow with the calendar).
    for c in ["dist_rto_rate_smooth", "pin_rto_rate_smooth", "courier_pin_rto_rate_smooth",
              "courier_tier_rto_rate_smooth", "cust_rto_rate_smooth"]:
        f[c] = f[c].round(2)
    f["pin_known_outcomes"] = np.minimum(f["pin_known_outcomes"], cfg["count_cap"])

    meta = df[["order_id", "order_ts", "customer_id", "payment_method", "is_rto", "final_status"]]
    out = pd.concat([meta, f[FEATURES]], axis=1)
    return out
