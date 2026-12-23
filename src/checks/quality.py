"""Reusable data-quality checks, run on both datasets (assignment sample and generated data).

    from src.checks.quality import run_checks, SCHEMAS
    report = run_checks(df, SCHEMAS["generated"])

Every check returns the number of problem rows; 0 = PASS. Nulls are only allowed in
columns listed with a reason.
"""
import pandas as pd

SCHEMAS = {
    "generated": {
        "id": "order_id", "time": "order_ts", "value": "order_value", "items": "num_items",
        "pincode": "typed_pincode", "status": "final_status", "label": "is_rto",
        "statuses": ["DELIVERED", "RTO", "IN_TRANSIT"], "max_items": 4,
        "period": ["2025-04-01", "2026-10-01"],
        "allowed_nulls": {
            "is_rto": "IN_TRANSIT: outcome not known yet",
            "outcome_known_at": "IN_TRANSIT: outcome not known yet",
            "delivery_attempts": "IN_TRANSIT: not finished",
            "rto_reason": "only filled for RTO orders",
        },
        "time_order": [("account_created", "order_ts"), ("order_ts", "outcome_known_at")],
    },
    "sample": {
        "id": "order_id", "time": "order_datetime", "value": "order_value", "items": "num_items",
        "pincode": "pincode", "status": "final_status", "label": "is_rto",
        "statuses": ["DELIVERED", "RTO"], "max_items": 10,
        "period": ["2026-04-01", "2026-10-01"],
        "skip_pincode_if": "pincode_missing",
        "allowed_nulls": {
            "pincode": "12 orders had no pincode (flagged pincode_missing)",
            "customer_prior_rto": "blanked where impossible (history_impossible)",
        },
        "time_order": [],
    },
}


def run_checks(df, schema):
    s = schema
    rows = []

    def add(name, bad, note=""):
        rows.append({"check": name, "problem_rows": int(bad), "result": "PASS" if bad == 0 else "FAIL", "note": note})

    needed = [s[k] for k in ("id", "time", "value", "items", "pincode", "status", "label")]
    missing = [c for c in needed if c not in df.columns]
    add("required columns present", len(missing), ", ".join(missing))
    if missing:
        return pd.DataFrame(rows)

    t = pd.to_datetime(df[s["time"]], errors="coerce")
    lo, hi = pd.Timestamp(s["period"][0]), pd.Timestamp(s["period"][1])
    add("order_id unique", df[s["id"]].duplicated().sum())
    add("order time parses", t.isna().sum())
    add("order time inside period", ((t < lo) | (t >= hi)).sum(), f"{s['period'][0]} to {s['period'][1]}")
    add("order value > 0", (pd.to_numeric(df[s["value"]], errors="coerce") <= 0).sum())
    add(f"items between 1 and {s['max_items']}", (~df[s["items"]].between(1, s["max_items"])).sum())

    pins = df[s["pincode"]]
    keep = pins.notna()
    if s.get("skip_pincode_if") in df.columns:
        keep &= df[s["skip_pincode_if"]] == 0
    add("pincode has 6 digits", (~pins[keep].astype(str).str.fullmatch(r"\d{6}")).sum())

    status, label = df[s["status"]], df[s["label"]]
    add("status is an allowed value", (~status.isin(s["statuses"])).sum(), "/".join(s["statuses"]))
    known = status.isin(["DELIVERED", "RTO"])
    add("label present when outcome known", (known & label.isna()).sum())
    add("label empty when outcome unknown", (~known & label.notna()).sum())
    add("label matches status", (known & ((label == 1) != (status == "RTO"))).sum())

    for before, after in s["time_order"]:
        b, a = pd.to_datetime(df[before]), pd.to_datetime(df[after])
        add(f"{before} <= {after}", (a < b).sum())

    nulls = df.isna().sum()
    unexpected = nulls[(nulls > 0) & ~nulls.index.isin(list(s["allowed_nulls"]))]
    add("no nulls outside allowed columns", int(unexpected.sum()),
        ", ".join(f"{c}: {n}" for c, n in unexpected.items()))
    report = pd.DataFrame(rows)
    allowed = pd.DataFrame([{"check": f"allowed nulls in {c}", "problem_rows": 0, "result": "INFO",
                             "note": f"{int(nulls.get(c, 0))} rows - {why}"} for c, why in s["allowed_nulls"].items()])
    return pd.concat([report, allowed], ignore_index=True)