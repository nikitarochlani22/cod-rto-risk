"""Assign each order to train / val / test using config/split.yaml (made in week 3)."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_split():
    with open(ROOT / "config" / "split.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)["splits"]


def assign_split(order_ts, splits=None):
    splits = splits or load_split()
    out = pd.Series("gap", index=order_ts.index)
    for name, (lo, hi) in splits.items():
        out[(order_ts >= lo) & (order_ts < pd.Timestamp(hi) + pd.Timedelta(days=1))] = name
    out[order_ts >= pd.Timestamp(splits["test"][1]) + pd.Timedelta(days=1)] = "too_recent"
    return out