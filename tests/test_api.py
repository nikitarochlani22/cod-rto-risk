"""API tests: the web service gives the same decisions as the pipeline, refuses bad orders, and logs.

Needs:  python -m src.models.train ; python -m src.decision.pipeline ; python -m src.serve.feature_store
"""
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "models" / f for f in ["lr_final.joblib", "prepaid.joblib", "input_bounds.json", "feature_store.joblib"]]
pytestmark = pytest.mark.skipif(not all(f.exists() for f in NEEDED),
                                reason="build the models and the feature store first (see tests/test_api.py)")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os
    from fastapi.testclient import TestClient
    os.environ["COD_LOG_PATH"] = str(tmp_path_factory.mktemp("logs") / "decisions.jsonl")
    from src.serve.app import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def first_orders():
    """The first 30 orders after the feature store's cut-off date, in time order."""
    from src.serve.feature_store import ORDER_FIELDS
    import yaml
    as_of = yaml.safe_load(open(ROOT / "config" / "split.yaml", encoding="utf-8"))["splits"]["test"][0]
    lg = pd.read_parquet(ROOT / "data" / "generated" / "orders_logged.parquet")
    lg = lg[lg.order_ts >= as_of].sort_values("order_ts", kind="stable").head(30)
    return [_payload(r, ORDER_FIELDS) for _, r in lg.iterrows()]


def _payload(r, fields):
    o = {k: r[k] for k in fields}
    o["order_ts"], o["account_created"] = str(o["order_ts"]), str(o["account_created"])
    for k in ["guest_checkout", "phone_valid", "multi_size"]:
        o[k] = bool(o[k])
    for k in ["num_items", "promised_days"]:
        o[k] = int(o[k])
    for k in ["order_value", "distance_km"]:
        o[k] = float(o[k])
    return o


def test_health(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and 0 <= h["holdout_share"] < 1


def test_score_matches_the_pipeline_on_the_training_features(client, first_orders):
    """End to end: raw order -> API, versus the saved feature row -> pipeline. Same risk, same action."""
    from src.decision.pipeline import DecisionPipeline
    pipe = DecisionPipeline.load()
    feats = pd.read_parquet(ROOT / "data" / "interim" / "features.parquet").set_index("order_id")
    for o in first_orders:                                   # in time order, so the live counts build up
        r = client.post("/score", json=o)
        assert r.status_code == 200, r.text
        got = r.json()
        ref = pipe.decide(feats.loc[[o["order_id"]]].reset_index()).iloc[0]
        assert got["risk"] == pytest.approx(ref.risk, abs=1e-4)
        assert got["action"] == ref.action
        assert len(got["explanation"]) > 10


def test_missing_field_is_refused(client, first_orders):
    o = dict(first_orders[0]); del o["courier"]
    assert client.post("/score", json=o).status_code == 422


def test_wrong_type_is_refused(client, first_orders):
    o = dict(first_orders[0], order_value="abc")
    assert client.post("/score", json=o).status_code == 422


def test_unknown_pincode_is_refused_with_a_reason(client, first_orders):
    o = dict(first_orders[0], typed_pincode="000000", order_id="X1")
    r = client.post("/score", json=o)
    assert r.status_code == 422 and "unknown pincode" in r.text


def test_every_decision_is_logged(client, first_orders):
    from src.serve.app import STATE
    before = STATE["log"].read_text(encoding="utf-8").count("\n") if STATE["log"].exists() else 0
    o = dict(first_orders[1], order_id="LOGTEST1")
    client.post("/score", json=o)
    lines = STATE["log"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == before + 1
    rec = json.loads(lines[-1])
    assert rec["order_id"] == "LOGTEST1" and "features" in rec and "latency_ms" in rec


def test_rapid_repeat_orders_raise_risk(client, first_orders):
    """The live store remembers orders: the same customer ordering again and again looks riskier."""
    o = dict(first_orders[2])
    risks = []
    for i in range(4):
        r = client.post("/score", json=dict(o, order_id=f"REPEAT{i}")).json()
        risks.append(r["risk"])
    assert risks[-1] > risks[0]