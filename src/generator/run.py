"""Run the whole generator and save the final files.

    python -m src.generator.run

Outputs (data/generated/, gitignored):
  orders_logged.parquet  - what the company's database contains. Hidden truth removed.
  orders_oracle.parquet  - every order (incl. abandoned) with hidden truth. For audits ONLY.
  blacklist.parquet      - pincodes blocked by the past policy.
Reports (committed):
  reports/calibration_report.md, reports/generated_columns.md
"""
import time

import numpy as np
import pandas as pd

from .addresses import make_addresses
from .config import ROOT, load_config
from .customers import make_customers
from .labels import make_labels
from .orders import make_orders
from .policy import apply_past_policy
from .report import calibration_checks, signal_check, write_report

# Columns of the logged file and what they are. "leakage_trap" columns exist in real
# company data but are only known AFTER dispatch: they must never be model inputs.
LOGGED_COLUMNS = {
    "order_id": "id",
    "customer_id": "id",
    "order_ts": "input",
    "account_created": "input",
    "device_id": "input",
    "guest_checkout": "input",
    "phone_valid": "input",
    "address": "input",
    "typed_pincode": "input",
    "city": "input",
    "state": "input",
    "category": "input",
    "first_item_id": "input",
    "num_items": "input",
    "multi_size": "input",
    "order_value": "input",
    "discount_pct": "input",
    "coupon_used": "input",
    "utm_source": "input",
    "payment_method": "input",
    "courier": "input",
    "warehouse": "input",
    "distance_km": "input",
    "promised_days": "input",
    "final_status": "label",
    "is_rto": "label",
    "outcome_known_at": "label_timing",
    "delivery_attempts": "leakage_trap",
    "rto_reason": "leakage_trap",
}


def generate(cfg=None, verbose=True):
    cfg = cfg or load_config()
    rng = np.random.default_rng(cfg["seed"])
    say = print if verbose else (lambda *a, **k: None)
    t = time.time()

    pins = pd.read_parquet(ROOT / "data" / "interim" / "pincodes_ref.parquet")
    prods = pd.read_parquet(ROOT / "data" / "interim" / "products_ref.parquet")

    customers = make_customers(pins, cfg["customers"], cfg["period"], rng)
    say(f"customers {len(customers):,}")
    addresses = make_addresses(customers, pins, cfg["addresses"], rng)
    orders = make_orders(customers, addresses, prods, cfg["orders"], cfg["period"], rng)
    say(f"orders {len(orders):,}")
    labels, info = make_labels(orders, customers, addresses, cfg["labels"],
                               cfg["night_order_effect"], cfg["orders"]["festive_windows"], rng)
    say(f"labels done {info}")
    logged, oracle, blacklist = apply_past_policy(orders, labels, cfg["past_policy"],
                                                  cfg["labels"]["snapshot"], rng)
    say(f"logged {len(logged):,} | oracle {len(oracle):,} | blacklist {len(blacklist):,}")

    # gate 1 checks (uses hidden columns, so run before they are removed)
    checks = calibration_checks(logged, oracle, customers, pins, cfg["validation"])
    signal = signal_check(logged, oracle, pins, cfg["validation"]["signal_check"])
    ok = write_report(checks, signal, ROOT / "reports" / "calibration_report.md",
                      cfg["validation"]["signal_check"]["min_auc"])
    say(f"checks pass: {(checks['pass'] == 'PASS').all()} | signal {signal} | pass: {ok}")

    # add the customer's visible details and city/state from the TYPED pincode
    vis_cust = customers[["customer_id", "account_created", "device_id", "guest_checkout", "phone_valid"]]
    place = pins.set_index("pincode")[["district", "state"]].rename(columns={"district": "city"})
    hidden_cust = customers[["customer_id", "hidden_type", "home_pincode", "tier"]]
    oracle = (oracle.merge(vis_cust, on="customer_id", how="left")
                    .merge(hidden_cust, on="customer_id", how="left")
                    .merge(addresses[["customer_id", "pincode_typo"]], on="customer_id", how="left")
                    .join(place, on="typed_pincode"))

    # the logged file: only what the company could see at the snapshot
    log = oracle[oracle["logged"] == 1].copy()
    pending = log["final_status"] == "IN_TRANSIT"
    log["is_rto"] = np.where(pending, np.nan, (log["final_status"] == "RTO").astype(float))
    log.loc[pending, "outcome_known_at"] = pd.NaT
    log = log[list(LOGGED_COLUMNS)].sort_values("order_ts").reset_index(drop=True)

    out = ROOT / "data" / "generated"
    out.mkdir(parents=True, exist_ok=True)
    log.to_parquet(out / "orders_logged.parquet", index=False)
    oracle.to_parquet(out / "orders_oracle.parquet", index=False)
    blacklist.reset_index().to_parquet(out / "blacklist.parquet", index=False)

    lines = ["# Generated columns (orders_logged.parquet)", "",
             "| Column | Role |", "|---|---|"] + [f"| {c} | {r} |" for c, r in LOGGED_COLUMNS.items()]
    lines += ["", "Roles: `input` = known at checkout, usable as a feature; `label` = target; "
              "`label_timing` = when the label became known (for point-in-time history only); "
              "`leakage_trap` = known only after dispatch, never a model input.", "",
              "Hidden truth (customer type, address type, pincode typo, p_true, potential outcomes, "
              "policy flags, abandoned orders) is only in orders_oracle.parquet.", ""]
    (ROOT / "reports" / "generated_columns.md").write_text("\n".join(lines), encoding="utf-8")

    say(f"saved to {out}  ({time.time() - t:.0f}s)")
    return log, oracle, blacklist


if __name__ == "__main__":
    generate()