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


def _sec(ts):
    """Timestamp -> whole seconds (int): far lighter in memory than pandas Timestamps."""
    return int(pd.Timestamp(ts).value // 10**9)


class FeatureStore:
    """Compact layout (ints and tuples, no pandas objects per customer), so the store fits a small server:
    matured  (key type, key) -> (outcomes, rtos) matured before as_of
    pending  (key type, key) -> sorted list of (ready second, rto), maturing after as_of
    cust     customer -> [orders, last order second, last address hash, address hashes, order seconds in last 24 h]
    dev      device   -> [customers, last order second, [(second, customer) in the last 7 days]]
    """

    def __init__(self, as_of, pincodes, cfg, matured, pending, cust, dev):
        self.as_of, self.cfg = pd.Timestamp(as_of), cfg
        self.pincodes = pincodes
        self.ref = pincodes.set_index("pincode")
        self.matured, self.pending, self.cust, self.dev = matured, pending, cust, dev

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
        ready_s = ready.astype("int64") // 10**9
        matured, pending = {}, defaultdict(list)
        for kt, k in keys.items():
            m = done & (ready < as_of)
            g = pd.DataFrame({"k": k[m], "r": df.is_rto[m]}).groupby("k").r.agg(["size", "sum"])
            matured.update({(kt, i): (float(n), float(r)) for i, n, r in zip(g.index, g["size"], g["sum"])})
            p = done & (ready >= as_of)
            for i, t, r in zip(k[p], ready_s[p], df.is_rto[p]):
                pending[(kt, i)].append((int(t), float(r)))
        for v in pending.values():
            v.sort()

        df = df.assign(address=df.address.map(_h), sec=df.order_ts.astype("int64") // 10**9)  # hashes, not addresses
        as_s = _sec(as_of)
        g = df.groupby("customer_id", sort=False)
        last = g[["sec", "address"]].last()
        addrs = df.drop_duplicates(["customer_id", "address"]).groupby("customer_id", sort=False).address.agg(tuple)
        rec = df[df.sec >= as_s - 24 * 3600].groupby("customer_id", sort=False).sec.agg(list)
        cust = {c: [int(n), int(t), a, addrs[c], [int(x) for x in rec.get(c, [])]]
                for c, n, t, a in zip(last.index, g.size().reindex(last.index), last.sec, last.address)}
        dl = df.groupby("device_id", sort=False).sec.last()
        dc = df.drop_duplicates(["device_id", "customer_id"]).groupby("device_id", sort=False).customer_id.agg(tuple)
        r = df[df.sec >= as_s - cfg["device_window_days"] * 86400]
        dr = pd.Series(list(zip(r.sec.astype(int), r.customer_id)), index=r.device_id).groupby(level=0, sort=False).agg(list)
        dev = {d: [dc[d], int(t), dr.get(d, [])] for d, t in dl.items()}
        return cls(as_of, pincodes, cfg, matured, dict(pending), cust, dev)

    def slim(self, days=90):
        """A smaller store for a small server: keeps every area rate (pincode, district, courier) but only the
        customers and devices that ordered in the last `days` days. An older customer is then scored like a
        new one (no past orders): the price of fitting in 512 MB."""
        cut = _sec(self.as_of) - days * 86400
        cust = {c: v for c, v in self.cust.items() if v[1] >= cut}
        dev = {d: v for d, v in self.dev.items() if v[1] >= cut}
        matured = {k: v for k, v in self.matured.items() if k[0] != "cust" or k[1] in cust}
        pending = {k: v for k, v in self.pending.items() if k[0] != "cust" or k[1] in cust}
        return FeatureStore(self.as_of, self.pincodes, self.cfg, matured, pending, cust, dev)

    def save(self, path):
        joblib.dump({"as_of": self.as_of, "cfg": self.cfg, "pincodes": self.pincodes, "matured": self.matured,
                     "pending": self.pending, "cust": self.cust, "dev": self.dev}, path, compress=3)

    @classmethod
    def load(cls, path):
        s = joblib.load(path)
        return cls(s["as_of"], s["pincodes"], s["cfg"], s["matured"], s["pending"], s["cust"], s["dev"])

    # ------------------------------------------------------------------ lookups
    def _known(self, kt, key, t_s):
        n, r = self.matured.get((kt, key), (0.0, 0.0))
        ev = self.pending.get((kt, key))
        if ev:
            j = bisect.bisect_left(ev, (t_s,))          # events that matured strictly before this order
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
        t, c, d = _sec(o["order_ts"]), o["customer_id"], o["device_id"]
        S, cfg = self.cfg["smoothing"], self.cfg

        # short-term behaviour (customer and device)
        n_prev, last_s, last_a, addrs, recent = self.cust.get(c, (0, None, None, (), []))
        f["log_mins_since_prev_order"] = np.log1p((t - last_s) / 60 if last_s is not None else 1e6)
        f["orders_last_24h"] = 1 + sum(x >= t - 24 * 3600 for x in recent)
        a = _h(o["address"])
        f["addr_changed_vs_prev"] = int(last_a is not None and a != last_a)
        f["cust_distinct_addresses"] = len(set(addrs) | {a})
        f["cust_prior_orders"] = n_prev
        custs, dlast_s, drecent = self.dev.get(d, ((), None, []))
        f["log_mins_since_prev_device_order"] = np.log1p((t - dlast_s) / 60 if dlast_s is not None else 1e6)
        f["accounts_on_device_total"] = len(set(custs) | {c})
        win = t - cfg["device_window_days"] * 86400
        f["accounts_on_device_7d"] = len({x for s_, x in drecent if s_ >= win} | {c})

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
        t, c, d = _sec(order["order_ts"]), order["customer_id"], order["device_id"]
        a = _h(order["address"])
        cs = self.cust.get(c) or [0, None, None, (), []]
        addrs = cs[3] if a in cs[3] else tuple(cs[3]) + (a,)
        self.cust[c] = [cs[0] + 1, t, a, addrs, [x for x in cs[4] if x >= t - 24 * 3600] + [t]]
        ds = self.dev.get(d) or [(), None, []]
        custs = ds[0] if c in ds[0] else tuple(ds[0]) + (c,)
        win = t - self.cfg["device_window_days"] * 86400
        self.dev[d] = [custs, t, [(x, y) for x, y in ds[2] if x >= win] + [(t, c)]]


def build_and_save(as_of=None, root=ROOT, slim_days=None, out=None):
    """Build the store from all logged orders before `as_of` (default: the start of the test period).
    slim_days: keep only customers and devices active in the last N days (for deployment)."""
    import yaml
    as_of = as_of or yaml.safe_load(open(root / "config" / "split.yaml", encoding="utf-8"))["splits"]["test"][0]
    logged = pd.read_parquet(root / "data" / "generated" / "orders_logged.parquet")
    pins = pd.read_parquet(root / "data" / "interim" / "pincodes_ref.parquet")
    store = FeatureStore.build(logged, pins, as_of)
    if slim_days:
        store = store.slim(slim_days)
    out = Path(out) if out else root / "models" / "feature_store.joblib"
    out.parent.mkdir(parents=True, exist_ok=True)
    store.save(out)
    return store, out


if __name__ == "__main__":
    import argparse
    import time
    ap = argparse.ArgumentParser()
    ap.add_argument("--slim", type=int, default=None, help="keep customers/devices active in the last N days")
    ap.add_argument("--out", default=None, help="where to save (default models/feature_store.joblib)")
    args = ap.parse_args()
    s = time.time()
    st, out = build_and_save(slim_days=args.slim, out=args.out)
    print(f"saved {out} (as of {st.as_of.date()}: {len(st.cust):,} customers, "
          f"{len(st.dev):,} devices, {len(st.matured):,} history keys) in {time.time() - s:.0f} s")
