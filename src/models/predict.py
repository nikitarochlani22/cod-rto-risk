"""Score orders with the saved final model: risk + reason codes. Used by the API in week 7.

    from src.models.predict import load_model, predict_orders
    model = load_model()
    out = predict_orders(model, features_df)          # one row per order: risk, risk_band, reasons

Input = the feature table built by src/features/build.py (one row per order, before dispatch).
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import yaml

from src.models.reasons import reason_codes

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
BANDS = [(0.15, "low"), (0.30, "medium"), (0.45, "high"), (1.01, "very high")]   # display only; actions come in week 6


def load_model(path=MODELS / "lr_final.joblib"):
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} not found: run  python -m src.models.train  first")
    model = joblib.load(path)
    meta_path = Path(path).with_name("lr_final_meta.json")
    model.meta_ = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model


def used_columns(model):
    """The input columns the model actually reads (not every column it was handed while fitting)."""
    return [c for name, t, cols in model[0].transformers_ if name != "remainder" and t != "drop" for c in cols]


def _check_input(model, X):
    forbidden = yaml.safe_load(open(ROOT / "config" / "features.yaml", encoding="utf-8"))["forbidden_inputs"]
    needed = used_columns(model)
    missing = [c for c in needed if c not in X.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    if X[needed].isna().any().any():
        bad = X[needed].columns[X[needed].isna().any()].tolist()
        raise ValueError(f"missing values in: {bad}")
    used_forbidden = [c for c in forbidden if c in needed]
    if used_forbidden:
        raise ValueError(f"model uses post-dispatch columns {used_forbidden}: leakage")


def band(p):
    return next(name for cut, name in BANDS if p < cut)


def predict_orders(model, X, with_reasons=True):
    """Risk for each order (0-1), a display band and, optionally, the reason codes."""
    _check_input(model, X)
    if with_reasons:
        out = reason_codes(model, X)
    else:
        out = pd.DataFrame({"risk": model.predict_proba(X)[:, 1]}, index=X.index)
    out.insert(1, "risk_band", out.risk.map(band))
    if "order_id" in X.columns:
        out.insert(0, "order_id", X["order_id"].values)
    return out


if __name__ == "__main__":
    feats = pd.read_parquet(ROOT / "data" / "interim" / "features.parquet")
    sample = feats[(feats.payment_method == "COD") & (feats.split == "test")].sample(5, random_state=1)
    for _, r in predict_orders(load_model(), sample).iterrows():
        print(f"\n{r.order_id}: risk {r.risk:.0%} ({r.risk_band})")
        for s in r.raises_risk: print("  +", s)
        for s in r.lowers_risk: print("  -", s)