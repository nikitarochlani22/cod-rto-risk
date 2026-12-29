"""Train and save the FINAL model (logistic regression), outside any notebook.

    python -m src.models.train

Fits on every COD order with a known label in the train + val periods (what a company knew
on the day before the test period), stores the training averages used by the reason codes,
and saves:
  models/lr_final.joblib        the fitted pipeline (preprocessing + logistic regression)
  models/lr_final_meta.json     what it was trained on, with which versions, and its test scores
  models/check_orders.parquet   100 test orders + their scores, so tests can prove predict.py
                                reproduces the training run exactly
"""
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

from src.models.evaluate import score
from src.models.logreg import lr_features, make_lr_model
from src.models.reasons import remember_train_mean

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
C_FINAL = 0.1


def load_cod(root=ROOT):
    feats = pd.read_parquet(root / "data" / "interim" / "features.parquet")
    df = feats[(feats.payment_method == "COD") & feats.is_rto.notna()]
    return df.sort_values("order_ts").reset_index(drop=True)


def main():
    split = yaml.safe_load(open(ROOT / "config" / "split.yaml", encoding="utf-8"))["splits"]
    df = load_cod()
    fit = df[df.split.isin(["train", "val"])]
    te = df[df.split == "test"]
    assert fit.order_ts.max() < pd.Timestamp(split["test"][0]), "training data reaches into the test period"

    model = remember_train_mean(make_lr_model(C_FINAL).fit(fit, fit.is_rto), fit)
    p_test = model.predict_proba(te)[:, 1]
    s = score(te.is_rto, p_test)

    MODELS.mkdir(exist_ok=True)
    joblib.dump(model, MODELS / "lr_final.joblib")
    check = te.sample(100, random_state=0)[["order_id"]].copy()
    check["risk"] = model.predict_proba(te.loc[check.index])[:, 1]
    check.to_parquet(MODELS / "check_orders.parquet", index=False)
    meta = {
        "model": "logistic regression (scikit-learn pipeline: one-hot + splines + scaling)",
        "C": C_FINAL,
        "features": lr_features(),
        "trained_on": {"orders": int(len(fit)), "from": str(fit.order_ts.min().date()),
                       "to": str(fit.order_ts.max().date()), "rto_rate": round(float(fit.is_rto.mean()), 4)},
        "test": {"orders": int(len(te)), "from": str(te.order_ts.min().date()), "to": str(te.order_ts.max().date()),
                 **{k: round(float(s[k]), 4) for k in ["roc_auc", "pr_auc", "log_loss", "brier", "ece"]}},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__},
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    (MODELS / "lr_final_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"trained on {len(fit):,} orders ({meta['trained_on']['from']} to {meta['trained_on']['to']})")
    print(f"test: AUC {s['roc_auc']:.4f} | log-loss {s['log_loss']:.4f} | ECE {s['ece']:.4f}")
    print("saved:", ", ".join(p.name for p in sorted(MODELS.iterdir())))


if __name__ == "__main__":
    main()