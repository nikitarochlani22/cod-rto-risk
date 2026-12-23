"""Leakage tests for the feature pipeline. Run: python -m pytest tests -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.build import FEATURES, build_features, load_feature_config

ROOT = Path(__file__).resolve().parents[1]
LOGGED = ROOT / "data" / "generated" / "orders_logged.parquet"
pytestmark = pytest.mark.skipif(not LOGGED.exists(), reason="run python -m src.generator.run first")


@pytest.fixture(scope="module")
def data():
    return (pd.read_parquet(LOGGED),
            pd.read_parquet(ROOT / "data" / "interim" / "pincodes_ref.parquet"))


def test_no_forbidden_inputs():
    forbidden = set(load_feature_config()["forbidden_inputs"])
    assert not forbidden & set(FEATURES), f"forbidden columns used as features: {forbidden & set(FEATURES)}"


def test_features_do_not_change_when_the_future_is_removed(data):
    """Features of orders before date T must be identical whether or not we know anything after T."""
    logged, pins = data
    T = pd.Timestamp("2025-09-01")
    full = build_features(logged, pins).set_index("order_id")

    past = logged[logged["order_ts"] < T].copy()
    unknown = past["outcome_known_at"] >= T            # outcomes not yet known at T
    past.loc[unknown, ["is_rto", "outcome_known_at"]] = np.nan
    past.loc[unknown, "final_status"] = "IN_TRANSIT"
    cut = build_features(past, pins).set_index("order_id")

    a = full.loc[cut.index, FEATURES]
    b = cut[FEATURES]
    num = [c for c in FEATURES if a[c].dtype != object and str(a[c].dtype) not in ("str", "string")]
    diff = (a[num] - b[num]).abs().max()
    assert (diff < 1e-9).all(), f"features changed when the future was removed:\n{diff[diff >= 1e-9]}"


def test_history_never_counts_the_order_itself(data):
    logged, pins = data
    f = build_features(logged, pins)
    first = f.groupby("customer_id").cumcount() == 0
    assert (f.loc[first, "cust_known_outcomes"] == 0).all()
    assert (f.loc[first, "cust_prior_orders"] == 0).all()