"""Stress tests: the decision pipeline on strange, broken and extreme orders.

Needs the saved models:  python -m src.models.train  then  python -m src.decision.pipeline
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDED = [ROOT / "models" / f for f in ["lr_final.joblib", "prepaid.joblib", "input_bounds.json"]]
pytestmark = pytest.mark.skipif(not all(f.exists() for f in NEEDED),
                                reason="run  python -m src.models.train  then  python -m src.decision.pipeline")


@pytest.fixture(scope="module")
def pipe():
    from src.decision.pipeline import DecisionPipeline
    return DecisionPipeline.load()


@pytest.fixture(scope="module")
def orders():
    f = pd.read_parquet(ROOT / "data" / "interim" / "features.parquet")
    return f[(f.split == "test") & (f.payment_method == "COD")].sample(500, random_state=0)


def _one(orders, **changes):
    o = orders.iloc[[0]].copy()
    for k, v in changes.items():
        o[k] = v
    return o


def test_normal_orders_match_the_notebook_policy(pipe, orders):
    """Parity: same actions as the per-tier policy of notebook 08 (no holdout)."""
    from src.audits.fairness import decide_with_tier_prices
    from src.decision.economics import order_economics
    out = pipe.decide(orders, explain=False, holdout_share=0)
    X = orders.assign(order_value=np.expm1(orders.log_order_value))
    p = pipe.model.predict_proba(X)[:, 1]
    q = pipe.prepaid_model.predict_proba(X)[:, 1]
    ref = decide_with_tier_prices(p, q, order_economics(X, pipe.costs), pipe.costs, X.tier,
                                  pipe.lam_by_tier, pipe.limits["lam_tier3"])
    assert (out.action == ref).all()
    assert out.risk.between(0, 1).all()


def test_missing_column_gives_clear_error(pipe, orders):
    with pytest.raises(ValueError, match="missing input columns.*courier"):
        pipe.decide(orders.drop(columns="courier").head(3))


def test_blank_value_gives_clear_error(pipe, orders):
    with pytest.raises(ValueError, match="blank values in.*distance_km"):
        pipe.decide(_one(orders, distance_km=np.nan))


def test_impossible_tier_is_refused(pipe, orders):
    with pytest.raises(ValueError, match="tier must be 1, 2 or 3"):
        pipe.decide(_one(orders, tier=5))


def test_unseen_categories_still_score(pipe, orders):
    out = pipe.decide(_one(orders, category="drones", utm_source="brand_new_app", courier="NewCourier"))
    assert out.risk.between(0.001, 0.999).all() and out.action.notna().all()
    assert len(out.explanation.iloc[0]) > 10


def test_extreme_values_are_clipped_not_trusted(pipe, orders):
    wild = _one(orders, log_order_value=np.log1p(1_000_000), distance_km=10_000, orders_last_24h=500,
                accounts_on_device_total=999, addr_len=5000)
    out = pipe.decide(wild)
    assert set(out.clipped.iloc[0]) >= {"log_order_value", "distance_km", "orders_last_24h"}
    # scored exactly like the same order at the edge of the training range
    edge = wild.copy()
    for c in out.clipped.iloc[0]:
        edge[c] = pipe.bounds[c][1]
    assert out.risk.iloc[0] == pytest.approx(pipe.decide(edge, explain=False).risk.iloc[0])
    assert 0 < out.risk.iloc[0] < 1


def test_brand_new_customer_and_new_pincode(pipe, orders):
    """Cold start: no history at all -> falls back to the smoothed priors, still a sensible score."""
    cold = _one(orders, cust_prior_orders=0, cust_known_outcomes=0, cust_known_rtos=0, cust_rto_rate_smooth=0.25,
                pin_known_outcomes=0, pin_rto_rate_smooth=0.28, dist_rto_rate_smooth=0.28,
                courier_pin_rto_rate_smooth=0.28, cust_distinct_addresses=1, accounts_on_device_total=1,
                accounts_on_device_7d=1, orders_last_24h=0, tier=2)
    out = pipe.decide(cold)
    assert 0.05 < out.risk.iloc[0] < 0.6


def test_junk_address_raises_risk(pipe, orders):
    """Behaviour check: the same order with a junk address must look riskier, never safer."""
    clean = _one(orders, addr_junk_word=0, addr_keyboard_mash=0, addr_short=0, addr_has_number=1)
    junk = _one(orders, addr_junk_word=1, addr_keyboard_mash=1, addr_short=1, addr_has_number=0)
    assert pipe.decide(junk, explain=False).risk.iloc[0] > pipe.decide(clean, explain=False).risk.iloc[0]


def test_holdout_is_stable_and_about_the_right_size(pipe, orders):
    a = pipe.decide(orders, explain=False, holdout_share=0.05)
    b = pipe.decide(orders, explain=False, holdout_share=0.05)
    assert (a.holdout == b.holdout).all()                      # same order -> same group every time
    assert (a.action[a.holdout] == "A1_allow_cod").all()
    assert 0.01 < a.holdout.mean() < 0.10
    assert pipe.decide(orders.head(50), explain=False, holdout_share=1.0).action.eq("A1_allow_cod").all()


def test_speed(pipe, orders):
    """One order (as the API sends it) well under a second; 500 orders in a few seconds."""
    one = orders.iloc[[1]]
    pipe.decide(one)                                           # warm-up
    t = []
    for _ in range(20):
        s = time.perf_counter(); pipe.decide(one); t.append(time.perf_counter() - s)
    assert np.median(t) < 0.5
    s = time.perf_counter(); pipe.decide(orders); assert time.perf_counter() - s < 15