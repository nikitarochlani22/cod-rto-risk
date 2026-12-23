"""Step 8 of the generator: validate the generated data (gate 1).

1. Calibration checks: key rates vs targets (config: validation.ranges).
2. Signal check: a simple logistic regression on VISIBLE columns only must be
   clearly better than chance (AUC >= min_auc) but below the oracle ceiling.
Writes reports/calibration_report.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import OneHotEncoder

JUNK_WORDS = {".", "xyz", "home", "call me", "near station", "na", "ghar", "same", "abc", "test address"}


def _simple_features(df, pincode_tier):
    """A few features a beginner could build from visible columns."""
    addr = df["address"].astype(str).str.strip().str.lower()
    X = pd.DataFrame({
        "tier": df["typed_pincode"].map(pincode_tier).fillna(0).astype(int).astype(str),
        "category": df["category"],
        "utm_source": df["utm_source"],
        "courier": df["courier"],
        "addr_has_digit": addr.str.contains(r"\d").astype(int),
        "addr_short": (addr.str.len() < 12).astype(int),
        "addr_junk_word": addr.isin(JUNK_WORDS).astype(int),
        "night": df["order_ts"].dt.hour.between(1, 4).astype(int),
        "num_items": df["num_items"],
        "log_value": np.log1p(df["order_value"]),
    })
    return X


def signal_check(logged, oracle, pincodes, cfg):
    tier_map = pincodes.set_index("pincode")["tier"]
    d = logged[(logged["payment_method"] == "COD") & (logged["final_status"] != "IN_TRANSIT")]
    cut = pd.Timestamp(cfg["train_before"])
    train = d[d["outcome_known_at"] < cut]                               # labels known before the cut
    test = d[d["order_ts"] >= cut + pd.Timedelta(days=cfg["test_gap_days"])]
    cat_cols = ["tier", "category", "utm_source", "courier"]
    Xtr, Xte = _simple_features(train, tier_map), _simple_features(test, tier_map)
    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Xtr[cat_cols])
    def mat(X):
        return np.hstack([enc.transform(X[cat_cols]), X.drop(columns=cat_cols).to_numpy(float)])
    model = LogisticRegression(max_iter=2000).fit(mat(Xtr), train["is_rto_true"])
    auc = roc_auc_score(test["is_rto_true"], model.predict_proba(mat(Xte))[:, 1])
    ceiling = roc_auc_score(test["is_rto_true"], test["p_true"])
    return {"train_rows": len(train), "test_rows": len(test), "simple_auc": round(auc, 3),
            "oracle_auc_test": round(ceiling, 3)}


def calibration_checks(logged, oracle, customers, pincodes, cfg):
    r = cfg["ranges"]
    tier_map = pincodes.set_index("pincode")["tier"]
    cod = logged[(logged["payment_method"] == "COD") & (logged["final_status"] != "IN_TRANSIT")].copy()
    pre = logged[(logged["payment_method"] == "PREPAID") & (logged["final_status"] != "IN_TRANSIT")]
    cod["tier"] = cod["typed_pincode"].map(tier_map)
    rate = lambda m: cod.loc[m, "is_rto_true"].mean()
    per_cust = logged[logged["is_duplicate"] == 0].groupby("customer_id").size()
    values = {
        "cod_rto": cod["is_rto_true"].mean(),
        "prepaid_rto": pre["is_rto_true"].mean(),
        "cod_share": (logged["payment_method"] == "COD").mean(),
        "tier3_vs_tier1": rate(cod["tier"] == 3) / rate(cod["tier"] == 1),
        "junk_vs_complete": rate(cod["address_type"] == "junk") / rate(cod["address_type"] == "complete"),
        "meta_vs_direct": rate(cod["utm_source"] == "meta_ads") / rate(cod["utm_source"] == "direct"),
        "complete_address_share": (logged["address_type"] == "complete").mean(),
        "junk_address_share": (logged["address_type"] == "junk").mean(),
        "meta_share": (logged["utm_source"] == "meta_ads").mean(),
        "one_time_customer_share": (per_cust == 1).mean(),
        "oracle_auc": roc_auc_score(cod["is_rto_true"], cod["p_true"]),
        "fashion_footwear_rto": rate(cod["category"].isin(["fashion", "footwear"])),
    }
    city = cod["typed_pincode"].map(pincodes.set_index("pincode")["district"])
    by_city = cod.groupby(city)["is_rto_true"].agg(["size", "mean"])
    by_city = by_city[by_city["size"] >= 30]                     # like the sample: small cities included
    values["city_rto_min"] = by_city["mean"].min()
    values["city_rto_max"] = by_city["mean"].max()
    rows = []
    for k, v in values.items():
        lo, hi = r[k]
        rows.append({"check": k, "value": round(float(v), 3), "target": f"{lo} - {hi}",
                     "pass": "PASS" if lo <= v <= hi else "FAIL"})
    return pd.DataFrame(rows)


def write_report(checks, signal, path, min_auc=0.60):
    sc = signal
    ok = sc["simple_auc"] >= min_auc and sc["simple_auc"] < sc["oracle_auc_test"]
    lines = ["# Calibration report", "",
             "Generated data checked against targets from the assignment sample and industry figures.", "",
             "| Check | Value | Target | Result |", "|---|---|---|---|"]
    lines += [f"| {c.check} | {c.value} | {c.target} | {c['pass']} |" for _, c in checks.iterrows()]
    lines += ["", "## Signal check (gate 1)", "",
              "Logistic regression on visible columns only, trained on earlier months, tested on later months.", "",
              f"- train rows: {sc['train_rows']:,} | test rows: {sc['test_rows']:,}",
              f"- simple model AUC: **{sc['simple_auc']}**",
              f"- oracle ceiling AUC (same test rows): **{sc['oracle_auc_test']}**",
              f"- result: **{'PASS' if ok else 'FAIL'}** (learnable, but not above the ceiling)", ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")
    return ok