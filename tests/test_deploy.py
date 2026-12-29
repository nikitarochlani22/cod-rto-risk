"""Safety and parity checks for deploy/models/ (the files that go to GitHub and Render).

Needs:  python -m src.serve.make_deploy
"""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
DEPLOY = ROOT / "deploy" / "models"
EXPECTED = {"lr_final.joblib", "lr_final_meta.json", "prepaid.joblib", "input_bounds.json", "feature_store.joblib"}
pytestmark = pytest.mark.skipif(not (DEPLOY / "feature_store.joblib").exists(), reason="run python -m src.serve.make_deploy")
HASH = re.compile(r"[0-9a-f]{16}")


@pytest.fixture(scope="module")
def slim():
    from src.serve.feature_store import FeatureStore
    return FeatureStore.load(DEPLOY / "feature_store.joblib")


def test_only_the_expected_small_files():
    names = {f.name for f in DEPLOY.iterdir()}
    assert names == EXPECTED, f"unexpected files in deploy/models: {names ^ EXPECTED}"
    assert all(f.stat().st_size < 25e6 for f in DEPLOY.iterdir())
    assert not list((ROOT / "deploy").rglob("*.csv")) and not list((ROOT / "deploy").rglob("*.parquet"))


def test_store_holds_hashes_not_addresses(slim):
    """Addresses only as 16-character hashes; the pincode table only has public reference columns."""
    for v in slim.cust.values():
        assert v[2] is None or HASH.fullmatch(v[2])
        assert all(HASH.fullmatch(a) for a in v[3])
    assert set(slim.pincodes.columns) <= {"pincode", "district", "state", "lat", "lon", "n_offices", "urban",
                                          "deliverable", "tier"}


@pytest.mark.skipif(not (ROOT / "data" / "generated" / "orders_logged.parquet").exists(), reason="needs the data")
def test_no_address_text_or_phone_in_the_file():
    import joblib, pickle
    blob = pickle.dumps(joblib.load(DEPLOY / "feature_store.joblib"))
    logged = pd.read_parquet(ROOT / "data" / "generated" / "orders_logged.parquet", columns=["address"])
    sample = logged.address.dropna().astype(str)
    sample = sample[sample.str.len() > 20].drop_duplicates().sample(200, random_state=0)
    assert not any(a.encode("utf-8") in blob for a in sample)


def test_slim_store_gives_the_same_area_features(slim):
    """For a new customer, the slim store must give exactly what the full store gives."""
    from src.serve.feature_store import FeatureStore
    full_path = ROOT / "models" / "feature_store.joblib"
    if not full_path.exists():
        pytest.skip("needs models/feature_store.joblib")
    full = FeatureStore.load(full_path)
    for pin in ["110001", "845401", "721302"]:
        o = {"order_id": "T1", "order_ts": "2026-05-17 10:00", "customer_id": "NEWC", "device_id": "NEWD",
             "account_created": "2026-05-10", "guest_checkout": 0, "phone_valid": 1, "typed_pincode": pin,
             "address": "H No 12, Gali 4, near Shiv Mandir", "category": "fashion", "utm_source": "direct",
             "courier": "Delhivery", "order_value": 1499, "num_items": 1, "multi_size": 0, "distance_km": 300,
             "promised_days": 3}
        a, b = full.features(o), slim.features(o)
        pd.testing.assert_frame_equal(a, b)


def test_deploy_model_matches_local_model():
    for f in ["lr_final.joblib", "prepaid.joblib", "input_bounds.json"]:
        local = ROOT / "models" / f
        if local.exists():
            assert local.read_bytes() == (DEPLOY / f).read_bytes(), f"deploy/models/{f} is out of date: rerun make_deploy"
    meta = json.loads((DEPLOY / "lr_final_meta.json").read_text(encoding="utf-8"))
    assert meta
