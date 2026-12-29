"""Drift monitor (src/monitor/drift.py) on small made-up data: no project data needed."""
import numpy as np
import pandas as pd

from src.monitor.drift import (apply_offsets, confirm, first_alerts, fit_offsets, psi, weekly_report)

RUNS = pd.date_range("2026-03-02", "2026-06-29", freq="W-MON")


def _orders(drift_from=None, lift=0.25, seed=0, n=60_000):
    """Orders Jan-Jun; risk known exactly. From `drift_from`, Shadowfax tier-3 truly returns `lift` more."""
    rng = np.random.default_rng(seed)
    ts = pd.Timestamp("2026-01-01") + pd.to_timedelta(rng.uniform(0, 180, n), unit="D")
    df = pd.DataFrame({"order_ts": ts, "tier": rng.choice([1, 2, 3], n, p=[.4, .35, .25]),
                       "courier": rng.choice(["Delhivery", "Shadowfax", "Xpressbees"], n),
                       "utm_source": rng.choice(["meta_ads", "direct"], n), "category": "fashion",
                       "risk": rng.uniform(0.05, 0.5, n)})
    true = df.risk.copy()
    if drift_from is not None:
        hit = (df.order_ts >= drift_from) & (df.courier == "Shadowfax") & (df.tier == 3)
        true[hit] = (true[hit] + lift).clip(upper=0.95)
    df["is_rto"] = (rng.random(n) < true).astype(float)
    return df


def test_no_confirmed_alert_when_the_model_is_right():
    rep = confirm(weekly_report(_orders(), RUNS))
    assert rep.confirmed.sum() == 0


def test_drift_is_found_in_the_right_segment_and_only_after_the_label_delay():
    start = pd.Timestamp("2026-04-01")
    rep = confirm(weekly_report(_orders(drift_from=start), RUNS))
    fa = first_alerts(rep)
    assert "courier=Shadowfax / tier=3" in set(fa.segment)
    # groups that do not contain Shadowfax tier 3 must stay quiet (its parents, e.g. tier=3, may alert)
    assert not {"courier=Delhivery", "courier=Xpressbees", "tier=1", "tier=2"} & set(fa.segment)
    first = fa.set_index("segment").loc["courier=Shadowfax / tier=3", "first_alert"]
    assert first >= start + pd.Timedelta(days=16)          # outcomes need 16 days to arrive


def test_window_uses_only_orders_with_known_outcomes():
    rep = weekly_report(_orders(), RUNS[:1])
    assert (rep.window_end == RUNS[0] - pd.Timedelta(days=16)).all()


def test_quick_fix_moves_only_the_alerted_segment():
    df = _orders(drift_from=pd.Timestamp("2026-01-01"), lift=0.2, seed=1)
    rep = confirm(weekly_report(df, RUNS))
    one = rep[rep.run_date == RUNS[-1]]
    win = df[(df.order_ts >= one.window_start.iloc[0]) & (df.order_ts < one.window_end.iloc[0])]
    offs = fit_offsets(win, one)
    assert list(offs) == [("courier", "tier")]           # the parents it dragged along (tier=3, ...) get no offset
    fixed = apply_offsets(win, offs)
    seg = (win.courier == "Shadowfax") & (win.tier == 3)
    assert abs(fixed[seg].mean() - win.is_rto[seg].mean()) < 1e-6 < 0.05 < abs(win.risk[seg].mean() - win.is_rto[seg].mean())
    assert np.allclose(fixed[~seg], win.risk[~seg])


def test_psi():
    rng = np.random.default_rng(0)
    a = rng.normal(size=20_000)
    assert psi(a, rng.normal(size=20_000)) < 0.01
    assert psi(a, rng.normal(1, 1, size=20_000)) > 0.25
    assert psi(pd.Series(["x"] * 50 + ["y"] * 50), pd.Series(["x"] * 90 + ["y"] * 10)) > 0.25
