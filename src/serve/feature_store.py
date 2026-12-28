"""Feature store for live scoring: turns a raw checkout order into the model's 42 features.

At checkout a shop knows the order itself (customer, device, pincode, address, value, ...), not the
history numbers the model needs (pincode return rate, customer's past orders, accounts on the device...).
The store keeps those numbers, built ONCE from the logged orders up to a cut-off time (`as_of`), and keeps
the short-term ones (orders in the last 24 h, accounts on a device in the last 7 days) up to date as new
orders arrive.

Same rules as training (src/features/build.py), so a live order gets exactly the features it would have
had in the training table:
  - order / address features: computed by build_features itself on the single order
  - history rates: only earlier COD orders that MATURED (order time + 16 days) before this order,
    smoothed pincode -> district -> tier prior, rounded to 0.01, pincode count capped at 30
  - orders placed in the 16 days before `as_of` are kept as "pending" and start counting when they mature
    (in production the store is rebuilt nightly; a replay shorter than 16 days needs nothing more)
  - privacy: the store keeps hashed customer ids (already hashed in the data) and a hash of each address,
    never the address text

    store = FeatureStore.build(logged, pincodes, as_of="2026-05-17")
    row = store.features(order_dict)     # one-row DataFrame, same columns as features.parquet
    store.add(order_dict)                # remember the order for the short-term counts
"""
import bisect
import hashlib
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.features.build import build_features, load_feature_config

ROOT = Path(__file__).resolve().parents[2]


def _h(address):
    """Addresses are only ever compared for equality, so the store keeps a short hash, never the text."""
    return hashlib.sha256(str(address).encode("utf-8")).hexdigest()[:16]


ORDER_FIELDS = ["order_id", "order_ts", "customer_id", "device_id", "account_created", "guest_checkout",
                "phone_valid", "typed_pincode", "address", "category", "utm_source", "courier", "order_value",
                "num_items", "multi_size", "distance_km", "promised_days"]


class FeatureStore:
    def __init__(self, as_of, pincodes, cfg, matured, pending, cust, dev):
        self.as_of, self.cfg = pd.Timestamp(as_of), cfg
        self.pincodes = pincodes
        self.ref = pincodes.set_index("pincode")
        self.matured = matured          # (key type, key) -> [outcomes, rtos], matured before as_of
        self.pending = pending          # (key type, key) -> sorted list of (ready time, rto), maturing after as_of
        self.cust = cust                # customer -> dict(n, last_ts, last_addr, addrs, recent)
        self.dev = dev                  # device -> dict(custs, last_ts, recent [(ts, customer)])

    # ------------------------------------------------------------------ build
    @classmethod
    def build(cls, logged, pincodes, as_of, cfg=None):
        cfg = cfg or load_feature_config()
        as_of = pd.Timestamp(as_of)
        ref = pincodes.set_index("pincode")
        df = logged[logged.order_ts < as_of].sort_values("order_ts", kind="stable")
        tier = df.typed_pincode.map(ref["tier"]).fillna(0).astype(int).astype(str)
        district = df.typed_pincode.map(ref["district"]).fillna("UNKNOWN")
        keys = {"district": district, "pin": df.typed_pincode, "cp": df.courier + "|" + df.typed_pincode,
                "ct": df.courier + "|" + tier, "cust": df.customer_id}
        done = (df.payment_method == "COD") & df.is_rto.notna()
        ready = df.order_ts + pd.Timedelta(days=cfg["mature_days"])
        matured, pending = {}, defaultdict(list)
        for kt, k in keys.items():
            m = done & (ready < as_of)
            g = pd.DataFrame({"k": k[m], "r": df.is_rto[m]}).groupby("k").r.agg(["size", "sum"])
            matured.update({(kt, i): [float(n), float(r)] for i, n, r in zip(g.index, g["size"], g["sum"])})
            p = done & (ready >= as_of)
            for i, t, r in zip(k[p], ready[p], df.is_rto[p]):
                pending[(kt, i)].append((t, float(r)))
        for v in pending.values():
            v.sort()

        recent_from = as_of - pd.Timedelta(hours=24)
        df = df.assign(address=df.address.map(_h))                        # keep hashes, not addresses
        g = df.groupby("customer_id", sort=False)
        last = g[["order_ts", "address"]].last()
        addrs = df.drop_duplicates(["customer_id", "address"]).groupby("customer_id", sort=False).address.agg(list)
        rec = df[df.order_ts >= recent_from].groupby("customer_id", sort=False).order_ts.agg(list)
        cust = {c: {"n": int(n), "last_ts": t, "last_addr": a, "addrs": set(addrs[c]), "recent": rec.get(c, [])}
                for c, n, t, a in zip(last.index, g.size().reindex(last.index), last.order_ts, last.address)}
        win_from = as_of - pd.Timedelta(days=cfg["device_window_days"])
        dl = df.groupby("device_id", sort=False).order_ts.last()
        dc = df.drop_duplicates(["device_id", "customer_id"]).groupby("device_id", sort=False).customer_id.agg(list)
        r = df[df.order_ts >= win_from]
        dr = pd.Series(list(zip(r.order_ts, r.customer_id)), index=r.device_id).groupby(level=0, sort=False).agg(list)
        dev = {d: {"custs": set(dc[d]), "last_ts": t, "recent": dr.get(d, [])} for d, t in dl.items()}
        return cls(as_of, pincodes, cfg, matured, dict(pending), cust, dev)

    def save(self, path):
        joblib.dump({"as_of": self.as_of, "cfg": self.cfg, "pincodes": self.pincodes, "matured": self.matured,
                     "pending": self.pending, "cust": self.cust, "dev": self.dev}, path, compress=3)

    @classmethod
    def load(cls, path):
        s = joblib.load(path)
        return cls(s["as_of"], s["pincodes"], s["cfg"], s["matured"], s["pending"], s["cust"], s["dev"])

    # ------------------------------------------------------------------ lookups
    def _known(self, kt, key, t):
        n, r = self.matured.get((kt, key), [0.0, 0.0])
        ev = self.pending.get((kt, key))
        if ev:
            j = bisect.bisect_left(ev, (t,))          # events that matured strictly before t
            n += j
            r += sum(x[1] for x in ev[:j])
        return n, r

    def check(self, order):
        missing = [f for f in ORDER_FIELDS if f not in order or order[f] is None]
        if missing:
            raise ValueError(f"missing order fields: {missing}")
        if str(order["typed_pincode"]) not in self.ref.index:
            raise ValueError(f"unknown pincode: {order['typed_pincode']}")

    def features(self, order):
        """One-row DataFrame with the same columns as data/interim/features.parquet."""
        self.check(order)
        o = {k: order[k] for k in ORDER_FIELDS}
        o["order_ts"], o["account_created"] = pd.Timestamp(o["order_ts"]), pd.Timestamp(o["account_created"])
        o["typed_pincode"] = str(o["typed_pincode"])
        one = pd.DataFrame([{**o, "payment_method": "COD", "is_rto": np.nan, "final_status": "PENDING"}])
        f = build_features(one, self.pincodes, self.cfg)      # order + address features: same code as training
        t, c, d = o["order_ts"], o["customer_id"], o["device_id"]
        S, cfg = self.cfg["smoothing"], self.cfg

        # short-term behaviour (customer and device)
        cs = self.cust.get(c, {"n": 0, "last_ts": None, "last_addr": None, "addrs": set(), "recent": []})
        mins = (t - cs["last_ts"]).total_seconds() / 60 if cs["last_ts"] is not None else 1e6
        f["log_mins_since_prev_order"] = np.log1p(mins)
        sec = lambda x: int(pd.Timestamp(x).value // 10**9)
        f["orders_last_24h"] = 1 + sum(sec(x) >= sec(t) - 24 * 3600 for x in cs["recent"])
        a = _h(o["address"])
        f["addr_changed_vs_prev"] = int(cs["last_addr"] is not None and a != cs["last_addr"])
        f["cust_distinct_addresses"] = len(cs["addrs"] | {a})
        f["cust_prior_orders"] = cs["n"]
        ds = self.dev.get(d, {"custs": set(), "last_ts": None, "recent": []})
        mins_d = (t - ds["last_ts"]).total_seconds() / 60 if ds["last_ts"] is not None else 1e6
        f["log_mins_since_prev_device_order"] = np.log1p(mins_d)
        f["accounts_on_device_total"] = len(ds["custs"] | {c})
        win = t - pd.Timedelta(days=cfg["device_window_days"])
        f["accounts_on_device_7d"] = len({x for ts, x in ds["recent"] if ts >= win} | {c})

        # history rates from matured outcomes
        tier = int(f["tier"].iloc[0])
        district = self.ref.loc[o["typed_pincode"], "district"]
        prior = cfg["tier_prior_rto"].get(tier, cfg["industry_prior_rto"])
        sm = lambda r, n, p, k: (r + k * p) / (n + k)
        dn, dr = self._known("district", district, t)
        dist = sm(dr, dn, prior, S["district_from_tier"])
        pn, pr = self._known("pin", o["typed_pincode"], t)
        pin = sm(pr, pn, dist, S["pincode_from_district"])
        cpn, cpr = self._known("cp", f"{o['courier']}|{o['typed_pincode']}", t)
        ctn, ctr = self._known("ct", f"{o['courier']}|{tier}", t)
        cn, cr = self._known("cust", c, t)
        f["dist_rto_rate_smooth"] = round(dist, 2)
        f["pin_known_outcomes"] = min(pn, cfg["count_cap"])
        f["pin_rto_rate_smooth"] = round(pin, 2)
        f["courier_pin_rto_rate_smooth"] = round(sm(cpr, cpn, pin, S["courier_pincode_from_pincode"]), 2)
        f["courier_tier_rto_rate_smooth"] = round(sm(ctr, ctn, prior, S["courier_tier_from_tier"]), 2)
        f["cust_known_outcomes"] = cn
        f["cust_known_rtos"] = cr
        f["cust_rto_rate_smooth"] = round(sm(cr, cn, cfg["industry_prior_rto"], S["customer_from_prior"]), 2)
        f["order_value"] = float(o["order_value"])
        return f

    def add(self, order):
        """Remember an order that was just scored (for the 24-hour and 7-day counts)."""
        t, c, d = pd.Timestamp(order["order_ts"]), order["customer_id"], order["device_id"]
        cs = self.cust.setdefault(c, {"n": 0, "last_ts": None, "last_addr": None, "addrs": set(), "recent": []})
        cs["n"] += 1; cs["last_ts"] = t; cs["last_addr"] = _h(order["address"]); cs["addrs"].add(cs["last_addr"])
        cs["recent"] = [x for x in cs["recent"] if x >= t - pd.Timedelta(hours=24)] + [t]
        ds = self.dev.setdefault(d, {"custs": set(), "last_ts": None, "recent": []})
        ds["custs"].add(c); ds["last_ts"] = t
        win = t - pd.Timedelta(days=self.cfg["device_window_days"])
        ds["recent"] = [(x, y) for x, y in ds["recent"] if x >= win] + [(t, c)]


def build_and_save(as_of=None, root=ROOT):
    """Build the store from all logged orders before `as_of` (default: the start of the test period)."""
    import yaml
    as_of = as_of or yaml.safe_load(open(root / "config" / "split.yaml", encoding="utf-8"))["splits"]["test"][0]
    logged = pd.read_parquet(root / "data" / "generated" / "orders_logged.parquet")
    pins = pd.read_parquet(root / "data" / "interim" / "pincodes_ref.parquet")
    store = FeatureStore.build(logged, pins, as_of)
    store.save(root / "models" / "feature_store.joblib")
    return store


if __name__ == "__main__":
    import time
    s = time.time()
    st = build_and_save()
    print(f"saved models/feature_store.joblib (as of {st.as_of.date()}: {len(st.cust):,} customers, "
          f"{len(st.dev):,} devices, {len(st.matured):,} history keys) in {time.time() - s:.0f} s")