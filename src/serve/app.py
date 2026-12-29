"""COD RTO decision API and demo website.

    uvicorn src.serve.app:app --reload          then open http://127.0.0.1:8000/

GET  /               the demo website (src/serve/static/)
POST /score          one checkout order (all raw fields) -> RTO risk, action (A1-A5), reason sentence
POST /score/simple   the website's short form: the fields a visitor types; the rest is filled in from
                     config/serving.yaml. Not remembered by the feature store and never in the holdout,
                     so one visitor's tries never change another's answers.
GET  /health         is the service up, which model, store date, holdout share
GET  /docs           the API's own page for developers

Needs (built offline, in models/):  python -m src.models.train ; python -m src.decision.pipeline ;
python -m src.serve.feature_store

Every decision is appended to logs/decisions.jsonl (time, order, features, risk, action, holdout, latency):
the raw material for drift monitoring and for measuring savings against the holdout (week 8).
Settings by environment variable: COD_HOLDOUT_SHARE (default: config/limits.yaml), COD_LOG_PATH.
"""
import ctypes
import gc
import json
import os
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
import yaml
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.decision.engine import LABELS
from src.decision.pipeline import DecisionPipeline
from src.serve.feature_store import FeatureStore

ROOT = Path(__file__).resolve().parents[2]
STATIC = Path(__file__).resolve().parent / "static"
SERVING = yaml.safe_load(open(ROOT / "config" / "serving.yaml", encoding="utf-8"))
STATE = {}


class Order(BaseModel):
    """What a shop's checkout knows about a COD order before dispatch."""
    order_id: str = Field(examples=["O00434148"])
    order_ts: datetime = Field(examples=["2026-05-17T10:30:00"])
    customer_id: str
    device_id: str
    account_created: datetime
    guest_checkout: bool
    phone_valid: bool
    typed_pincode: str = Field(examples=["110001"])
    address: str = Field(examples=["H No 12, Gali 4, near Shiv Mandir, Laxmi Nagar"])
    category: str = Field(examples=["fashion"])
    utm_source: str = Field(examples=["meta_ads"])
    courier: str = Field(examples=["Delhivery"])
    order_value: float = Field(gt=0, examples=[1299])
    num_items: int = Field(ge=1, examples=[2])
    multi_size: bool
    distance_km: float = Field(ge=0, examples=[540])
    promised_days: int = Field(ge=0, examples=[4])


class SimpleOrder(BaseModel):
    """The website's short form."""
    order_value: float = Field(gt=0, le=1_000_000, examples=[1499])
    category: Literal[tuple(SERVING["categories"])] = Field(examples=["fashion"])
    typed_pincode: str = Field(examples=["110001"])
    address: str = Field(min_length=1, max_length=300, examples=["H No 12, Gali 4, near Shiv Mandir, Laxmi Nagar"])
    customer: Literal["old_account", "new_account", "guest"] = Field(examples=["new_account"])
    utm_source: Literal[tuple(SERVING["traffic_sources"])] = "direct"
    courier: Literal[tuple(SERVING["couriers"])] = "Delhivery"
    num_items: int = Field(1, ge=1, le=20)
    multi_size: bool = False
    orders_last_24h: int = Field(1, ge=1, le=50)


class Decision(BaseModel):
    order_id: str
    risk: float
    risk_band: str
    action: str
    action_label: str
    holdout: bool
    expected_gain_vs_cod: float
    explanation: str
    clipped: list[str]
    latency_ms: float
    model_version: str
    tier: int
    action_values: dict[str, float]


@asynccontextmanager
async def lifespan(app):
    pipe = DecisionPipeline.load()
    share = os.environ.get("COD_HOLDOUT_SHARE")
    if share is not None:
        pipe.holdout_share = float(share)
    STATE["pipe"] = pipe
    STATE["store"] = FeatureStore.load(ROOT / "models" / "feature_store.joblib")
    gc.collect()                         # give back the memory used while unpacking the store (small servers)
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):    # not Linux: nothing to do
        pass
    STATE["log"] = Path(os.environ.get("COD_LOG_PATH", ROOT / "logs" / "decisions.jsonl"))
    STATE["log"].parent.mkdir(parents=True, exist_ok=True)
    STATE["version"] = pipe.model.meta_.get("created", "unknown")
    yield
    STATE.clear()


app = FastAPI(title="COD RTO decision API", version="1.1", lifespan=lifespan,
              description="Risk of return-to-origin for a cash-on-delivery order, and the most profitable "
                          "action under business and fairness limits. Semi-synthetic data.")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    pipe, store = STATE["pipe"], STATE["store"]
    return {"status": "ok", "model_version": STATE["version"], "feature_store_as_of": str(store.as_of.date()),
            "holdout_share": pipe.holdout_share, "tier_prices": pipe.lam_by_tier}


def _decide(row, order_id, o, start, mode, holdout_share=None):
    """Score one feature row, log it, and build the answer."""
    d = STATE["pipe"].decide(row, holdout_share=holdout_share).iloc[0]
    ms = (time.perf_counter() - start) * 1000
    out = Decision(order_id=order_id, risk=round(float(d.risk), 4), risk_band=d.risk_band, action=d.action,
                   action_label=LABELS[d.action], holdout=bool(d.holdout),
                   expected_gain_vs_cod=round(float(d.gain_vs_cod), 2), explanation=d.explanation,
                   clipped=list(d.clipped), latency_ms=round(ms, 1), model_version=STATE["version"],
                   tier=int(row["tier"].iloc[0]), action_values={k: round(v, 2) for k, v in d.action_values.items()})
    feats = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.iloc[0].items()
             if k not in ("order_ts", "is_rto", "final_status", "payment_method")}
    with open(STATE["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mode": mode,
                            "order_ts": o["order_ts"].isoformat(), **out.model_dump(), "features": feats},
                           default=str) + "\n")
    return out


@app.post("/score", response_model=Decision)
def score(order: Order):
    start = time.perf_counter()
    store = STATE["store"]
    o = order.model_dump()
    for k in ["guest_checkout", "phone_valid", "multi_size"]:
        o[k] = int(o[k])
    o["order_ts"] = o["order_ts"].replace(tzinfo=None)
    o["account_created"] = o["account_created"].replace(tzinfo=None)
    try:
        row = store.features(o)
        out = _decide(row, order.order_id, o, start, "checkout")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    store.add(o)
    return out


@app.post("/score/simple", response_model=Decision)
def score_simple(order: SimpleOrder):
    """Fill in what a visitor does not type, score, and forget: a new customer and device every time."""
    start = time.perf_counter()
    store = STATE["store"]
    pin = str(order.typed_pincode).strip()
    if pin not in store.ref.index:
        raise HTTPException(status_code=422, detail=f"unknown pincode: {pin}")
    tier = int(store.ref.loc[pin, "tier"])
    hh, mm = (int(x) for x in SERVING["order_time"].split(":"))
    ts = store.as_of.normalize() + pd.Timedelta(hours=hh, minutes=mm)
    o = {"order_id": "WEB-" + uuid.uuid4().hex[:10], "order_ts": ts, "customer_id": "WEBC-" + uuid.uuid4().hex,
         "device_id": "WEBD-" + uuid.uuid4().hex,
         "account_created": ts - pd.Timedelta(days=SERVING["account_age_days"][order.customer]),
         "guest_checkout": int(order.customer == "guest"), "phone_valid": 1, "typed_pincode": pin,
         "address": order.address, "category": order.category, "utm_source": order.utm_source,
         "courier": order.courier, "order_value": order.order_value, "num_items": order.num_items,
         "multi_size": int(order.multi_size), "distance_km": SERVING["distance_km_by_tier"][tier],
         "promised_days": SERVING["promised_days_by_tier"][tier]}
    try:
        row = store.features(o).copy()
        n = order.orders_last_24h
        if n > 1:                     # the same customer ordered n-1 times in the last few minutes
            row["orders_last_24h"] = n
            row["log_mins_since_prev_order"] = np.log1p(10)
            row["cust_prior_orders"] = n - 1
        return _decide(row, o["order_id"], o, start, "website", holdout_share=0)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
