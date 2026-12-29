"""Drift monitoring: is the model still right, group by group?

Two kinds of drift, two kinds of checks:
  * INPUT drift (what customers send changes): PSI of each feature vs training. Instant, no labels needed.
  * RISK drift (the same kind of order now returns more often): predicted vs actual RTO rate per segment.
    Needs labels, so it runs on orders placed 16-44 days ago (16-day label delay, 28-day window).

The July 2026 drift in this project changes RISK, not INPUTS (Meta ads and Shadowfax in tier 3 get riskier,
but their share of orders stays the same), so only the second check can see it.

Alert rule (per segment, per weekly run):  n >= min_orders  AND  |actual - predicted| >= min_gap
AND  |z| >= z_alert, where z = (RTOs seen - RTOs expected) / sqrt(sum p(1-p)). The z-test lets a big
segment alert on a small but real gap (Meta, +3 pts) and stops a small segment alerting on noise.
An alert is CONFIRMED (acted on) only after 2 weekly runs in a row (see confirm()).

Quick fix for an alerted segment: a logit offset (fitted so its recent matured orders average the actual
RTO rate) added to that segment's scores until the next retrain. Proper fix: retrain on a recent window.

In production the check must use orders that really went out as PLAIN COD (A1 + the 5% holdout), because
the model predicts "risk if sent as plain COD"; A2/A4 orders return less by design.
"""
import numpy as np
import pandas as pd

SEGMENTS = {
    "overall": [],
    "tier": ["tier"],
    "traffic source": ["utm_source"],
    "courier": ["courier"],
    "courier x tier": ["courier", "tier"],
    "category": ["category"],
}
LABEL_DELAY_DAYS = 16


def _logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def _segment_name(kind, key):
    if kind == "overall":
        return "all orders"
    key = key if isinstance(key, tuple) else (key,)
    return " / ".join(f"{c}={v}" for c, v in zip(SEGMENTS[kind], key))


def calibration_by_segment(df, risk_col="risk", min_orders=100, z_alert=3.0, min_gap=0.02, segments=SEGMENTS):
    """One row per segment: orders, predicted and actual RTO rate, gap, z, alert."""
    rows = []
    d = df.assign(_var=df[risk_col] * (1 - df[risk_col]))
    for kind, cols in segments.items():
        groups = [((), d)] if not cols else d.groupby(cols if len(cols) > 1 else cols[0], observed=True)
        for key, g in groups:
            n = len(g)
            if n == 0:
                continue
            pred, act = g[risk_col].mean(), g["is_rto"].mean()
            z = (g["is_rto"].sum() - g[risk_col].sum()) / np.sqrt(max(g["_var"].sum(), 1e-9))
            rows.append({"kind": kind, "segment": _segment_name(kind, key), "orders": n, "predicted": pred,
                         "actual": act, "gap": act - pred, "z": z,
                         "alert": bool(n >= min_orders and abs(act - pred) >= min_gap and abs(z) >= z_alert)})
    return pd.DataFrame(rows)


def weekly_report(df, run_dates, window_days=28, label_delay_days=LABEL_DELAY_DAYS, **kw):
    """Run the check every week. On run date d it uses orders placed in [d - delay - window, d - delay):
    old enough that their outcome is known, recent enough to show drift."""
    out = []
    for d in pd.to_datetime(run_dates):
        end = d - pd.Timedelta(days=label_delay_days)
        win = df[(df.order_ts >= end - pd.Timedelta(days=window_days)) & (df.order_ts < end)]
        if len(win):
            out.append(calibration_by_segment(win, **kw).assign(run_date=d, window_start=end - pd.Timedelta(days=window_days), window_end=end))
    return pd.concat(out, ignore_index=True)


def confirm(report, weeks=2):
    """An alert counts only if the segment is flagged in `weeks` weekly runs IN A ROW.
    Orders in one window share days, couriers and campaigns, so a single-week z of 3 is less rare than
    the textbook 0.3%; on the drift-free weeks of this project 2.3% of checks alerted once, none twice."""
    r = report.sort_values(["segment", "run_date"]).copy()
    streak = r.groupby("segment")["alert"].transform(lambda a: a.groupby((~a).cumsum()).cumsum())
    r["confirmed"] = streak >= weeks
    return r.sort_index()


def first_alerts(report, col="confirmed"):
    """When did each segment first get a confirmed alert, and in how many weekly runs was it confirmed?"""
    a = report[report[col]]
    if a.empty:
        return pd.DataFrame(columns=["segment", "first_alert", "weeks_flagged", "gap_at_first_alert", "orders_at_first_alert"])
    first = a.sort_values("run_date").groupby("segment").first()
    return pd.DataFrame({"first_alert": first.run_date, "weeks_flagged": a.groupby("segment").size(),
                         "gap_at_first_alert": first.gap, "orders_at_first_alert": first.orders}
                        ).reset_index().sort_values("first_alert")


def psi(expected, actual, bins=10):
    """Population stability index of one feature (numbers: training deciles; text: categories)."""
    e, a = pd.Series(expected).dropna(), pd.Series(actual).dropna()
    if e.dtype.kind in "biuf" and e.nunique() > bins:
        edges = np.unique(np.quantile(e, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        e, a = pd.cut(e, edges), pd.cut(a, edges)
    pe = e.value_counts(normalize=True)
    pa = a.value_counts(normalize=True).reindex(pe.index, fill_value=0)
    pe, pa = pe.clip(lower=1e-4), pa.clip(lower=1e-4)
    return float(((pa - pe) * np.log(pa / pe)).sum())


def input_drift(train, recent, columns):
    """PSI of each column, recent vs training. Rule of thumb: < 0.1 stable, 0.1-0.25 watch, > 0.25 moved."""
    rows = [{"feature": c, "psi": psi(train[c], recent[c])} for c in columns]
    r = pd.DataFrame(rows).sort_values("psi", ascending=False, ignore_index=True)
    r["status"] = pd.cut(r.psi, [-1, 0.1, 0.25, np.inf], labels=["stable", "watch", "moved"])
    return r


def _sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fit_offset(risk, is_rto, iters=30):
    """The logit shift o for which the shifted scores average exactly the actual RTO rate (Newton steps)."""
    z, target, o = _logit(np.asarray(risk)), float(np.mean(is_rto)), 0.0
    for _ in range(iters):
        q = _sigmoid(z + o)
        step = (q.mean() - target) / max((q * (1 - q)).mean(), 1e-9)
        o -= step
        if abs(step) < 1e-8:
            break
    return float(o)


def apply_offsets(df, offsets, risk_col="risk"):
    """Quick fix: shift the scores of segments by their logit offsets.
    offsets: {(column tuple): {key tuple: offset}} e.g. {("courier", "tier"): {("Shadowfax", 3): 0.45}}."""
    z = _logit(df[risk_col].to_numpy()).copy()
    for cols, table in offsets.items():
        keys = list(zip(*(df[c] for c in cols)))
        z += np.array([table.get(k, 0.0) for k in keys])
    return pd.Series(_sigmoid(z), index=df.index)


def fit_offsets(window, report_one_run, risk_col="risk", min_gap=0.02, z_alert=3.0, segments=SEGMENTS):
    """Offsets for the segments flagged in ONE weekly run, fitted on that run's window of matured orders.
    Most specific segments go first (courier x tier before courier or tier); after each fix the remaining
    flagged segments are re-checked on the patched scores, so a parent segment that was only flagged because
    of the drifting child (e.g. all of tier 3 because of Shadowfax tier 3) gets no offset of its own.
    The overall level is never patched here: that is the retrain's job."""
    flag = report_one_run["confirmed"] if "confirmed" in report_one_run else report_one_run["alert"]
    todo = report_one_run[flag & (report_one_run.kind != "overall")].copy()
    if todo.empty:
        return {}
    todo["order"] = [(-len(segments[k]), -abs(z)) for k, z in zip(todo.kind, todo.z)]
    todo = todo.sort_values("order")
    w, offsets = window.copy(), {}
    for _, r in todo.iterrows():
        cols = tuple(segments[r.kind])
        key = tuple(_parse(v.split("=", 1)[1]) for v in r.segment.split(" / "))
        m = np.logical_and.reduce([w[c] == k for c, k in zip(cols, key)])
        g = w[m]
        gap = g.is_rto.mean() - g[risk_col].mean()
        z = (g.is_rto.sum() - g[risk_col].sum()) / np.sqrt(max((g[risk_col] * (1 - g[risk_col])).sum(), 1e-9))
        if abs(gap) < min_gap or abs(z) < z_alert:
            continue                                       # explained by a more specific fix already applied
        o = fit_offset(g[risk_col], g.is_rto)
        offsets.setdefault(cols, {})[key] = o
        w.loc[m, risk_col] = _sigmoid(_logit(g[risk_col].to_numpy()) + o)
    return offsets


def _parse(v):
    try:
        return int(v)
    except ValueError:
        return v


def patch_week_by_week(df, report, risk_col="risk", **kw):
    """Replay the quick fix: orders placed in the week after each run get the offsets fitted at that run
    (always against the ORIGINAL model, so offsets never pile up). Returns the patched risk."""
    out = df[risk_col].copy()
    runs = sorted(report.run_date.unique())
    for i, d in enumerate(runs):
        one = report[report.run_date == d]
        win = df[(df.order_ts >= one.window_start.iloc[0]) & (df.order_ts < one.window_end.iloc[0])]
        offs = fit_offsets(win, one, risk_col, **kw)
        end = runs[i + 1] if i + 1 < len(runs) else d + pd.Timedelta(days=7)
        idx = df.index[(df.order_ts >= d) & (df.order_ts < end)]
        if offs and len(idx):
            out.loc[idx] = apply_offsets(df.loc[idx], offs, risk_col).to_numpy()
    return out


def null_false_alarms(df, run_dates, seeds=20, risk_col="risk", **kw):
    """How often does the monitor raise a CONFIRMED alert when the model is perfectly right?
    Outcomes are redrawn from the model's own risk (a world with no drift), the monitor is run, alerts counted."""
    rows = []
    for s in range(seeds):
        rng = np.random.default_rng(s)
        fake = df.assign(is_rto=(rng.random(len(df)) < df[risk_col]).astype(float))
        rep = confirm(weekly_report(fake, run_dates, risk_col=risk_col, **{k: v for k, v in kw.items() if k != "weeks"}),
                      kw.get("weeks", 2))
        rows.append({"seed": s, "checks": len(rep), "single_alerts": int(rep.alert.sum()), "confirmed": int(rep.confirmed.sum()),
                     "segments_confirmed": rep.loc[rep.confirmed, "segment"].nunique()})
    return pd.DataFrame(rows)
