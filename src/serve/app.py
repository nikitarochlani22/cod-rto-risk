"""COD RTO decision API.

    uvicorn src.serve.app:app --reload          then open http://127.0.0.1:8000/docs

POST /score   one checkout order (raw fields) -> RTO risk, action (A1-A5), reason sentence
GET  /health  is the service up, which model, store date, holdout share

Needs (built offline, in models/):  python -m src.models.train ; python -m src.decision.pipeline ;
python -m src.serve.feature_store

Every decision is appended to logs/decisions.jsonl (time, order, features, risk, action, holdout, latency):
the raw material for drift monitoring and for measuring savings against the holdout (week 8).
Settings by environment variable: COD_HOLDOUT_SHARE (default: config/limits.yaml), COD_LOG_PATH.
"""
import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from src.decision.engine import LABELS
from src.decision.pipeline import DecisionPipeline
from src.serve.feature_store import FeatureStore

ROOT = Path(__file__).resolve().parents[2]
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


@asynccontextmanager
async def lifespan(app):
    pipe = DecisionPipeline.load()
    share = os.environ.get("COD_HOLDOUT_SHARE")
    if share is not None:
        pipe.holdout_share = float(share)
    STATE["pipe"] = pipe
    STATE["store"] = FeatureStore.load(ROOT / "models" / "feature_store.joblib")
    STATE["log"] = Path(os.environ.get("COD_LOG_PATH", ROOT / "logs" / "decisions.jsonl"))
    STATE["log"].parent.mkdir(parents=True, exist_ok=True)
    STATE["version"] = pipe.model.meta_.get("created", "unknown")
    yield
    STATE.clear()


app = FastAPI(title="COD RTO decision API", version="1.0", lifespan=lifespan,
              description="Risk of return-to-origin for a cash-on-delivery order, and the most profitable "
                          "action under business and fairness limits. Semi-synthetic data.")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse("/docs")


@app.get("/health")
def health():
    pipe, store = STATE["pipe"], STATE["store"]
    return {"status": "ok", "model_version": STATE["version"], "feature_store_as_of": str(store.as_of.date()),
            "holdout_share": pipe.holdout_share, "tier_prices": pipe.lam_by_tier}


@app.post("/score", response_model=Decision)
def score(order: Order):
    start = time.perf_counter()
    pipe, store = STATE["pipe"], STATE["store"]
    o = order.model_dump()
    for k in ["guest_checkout", "phone_valid", "multi_size"]:
        o[k] = int(o[k])
    o["order_ts"] = o["order_ts"].replace(tzinfo=None)
    o["account_created"] = o["account_created"].replace(tzinfo=None)
    try:
        row = store.features(o)
        d = pipe.decide(row).iloc[0]
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    store.add(o)
    ms = (time.perf_counter() - start) * 1000
    out = Decision(order_id=order.order_id, risk=round(float(d.risk), 4), risk_band=d.risk_band, action=d.action,
                   action_label=LABELS[d.action], holdout=bool(d.holdout),
                   expected_gain_vs_cod=round(float(d.gain_vs_cod), 2), explanation=d.explanation,
                   clipped=list(d.clipped), latency_ms=round(ms, 1), model_version=STATE["version"])
    feats = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.iloc[0].items()
             if k not in ("order_ts", "is_rto", "final_status", "payment_method")}
    with open(STATE["log"], "a", encoding="utf-8") as f:
        f.write(json.dumps({"logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "order_ts": o["order_ts"].isoformat(), **out.model_dump(), "features": feats},
                           default=str) + "\n")
    return out