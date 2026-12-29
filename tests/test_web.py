"""Website tests: the page and its files load, and the short form gives sensible, real answers.

Needs:  python -m src.models.train ; python -m src.decision.pipeline ; python -m src.serve.feature_store
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "models" / f for f in ["lr_final.joblib", "prepaid.joblib", "input_bounds.json", "feature_store.joblib"]]
pytestmark = pytest.mark.skipif(not all(f.exists() for f in NEEDED),
                                reason="build the models and the feature store first (see tests/test_api.py)")

BASE = {"order_value": 1499, "category": "fashion", "typed_pincode": "110001",
        "address": "H No 12, Gali 4, near Shiv Mandir, Laxmi Nagar", "customer": "old_account",
        "utm_source": "google_ads", "courier": "Delhivery"}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    from fastapi.testclient import TestClient
    os.environ["COD_LOG_PATH"] = str(tmp_path_factory.mktemp("logs") / "decisions.jsonl")
    from src.serve.app import app
    with TestClient(app) as c:
        yield c


def test_homepage_and_files_load(client):
    r = client.get("/")
    assert r.status_code == 200 and "COD Risk Engine" in r.text and "/static/app.js" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/docs").status_code == 200


def test_simple_score_returns_all_five_actions(client):
    d = client.post("/score/simple", json=BASE).json()
    assert 0 < d["risk"] < 1 and d["tier"] in (1, 2, 3)
    assert set(d["action_values"]) == {"A1_allow_cod", "A2_confirmation", "A3_upi_discount",
                                        "A4_partial_advance", "A5_prepaid_only"}
    assert d["holdout"] is False                                # website tries are never in the holdout


def test_website_examples_all_score(client):
    """The four example orders the page starts from must work with this data (pincodes known, etc.)."""
    for o in [dict(BASE, category="accessories", order_value=899),
              dict(BASE, typed_pincode="845401", customer="new_account", utm_source="meta_ads", order_value=2499,
                   address="Ward 7, near bus stand, Rampur road"),
              dict(BASE, customer="guest", address="test", orders_last_24h=3, num_items=2, multi_size=True),
              dict(BASE, category="electronics", order_value=6500)]:
        r = client.post("/score/simple", json=o)
        assert r.status_code == 200, r.text


def test_simple_answers_are_repeatable_and_not_remembered(client):
    """Same form twice -> same answer: one visitor's tries never change the next visitor's result."""
    a = client.post("/score/simple", json=BASE).json()
    b = client.post("/score/simple", json=BASE).json()
    assert a["risk"] == b["risk"] and a["action"] == b["action"]


def test_what_if_controls_move_risk_the_right_way(client):
    calm = client.post("/score/simple", json=BASE).json()["risk"]
    junk = client.post("/score/simple", json=dict(BASE, address="test")).json()["risk"]
    rush = client.post("/score/simple", json=dict(BASE, orders_last_24h=5)).json()["risk"]
    assert junk > calm and rush > calm


def test_bad_form_values_are_refused(client):
    assert client.post("/score/simple", json=dict(BASE, customer="vip")).status_code == 422
    assert client.post("/score/simple", json=dict(BASE, category="drones")).status_code == 422
    assert client.post("/score/simple", json=dict(BASE, order_value=-5)).status_code == 422
    r = client.post("/score/simple", json=dict(BASE, typed_pincode="000000"))
    assert r.status_code == 422 and "unknown pincode" in r.text
