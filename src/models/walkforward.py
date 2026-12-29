"""Walk-forward validation: repeat "train on the past -> score the next period" several times.

For a fold whose scoring window starts at T:
  fit window   : orders placed before T - gap - calib_days
  calib window : the last `calib_days` before T - gap   (calibrator fitted here)
  score window : T to the next fold start (never past `stop`, so the test split is untouched)
Every label used for fitting or calibrating is known before T (gap = longest label delay).
"""
import pandas as pd

from .calibrate import fit_calibrator


def walk_forward(df, make_model, starts, stop, gap_days=16, calib_days=31):
    """df: COD orders with known labels, features and order_ts. make_model(): unfitted model with
    fit/predict_proba. Returns one row per scored order with the fold, raw and calibrated scores."""
    gap, calib = pd.Timedelta(days=gap_days), pd.Timedelta(days=calib_days)
    edges = [pd.Timestamp(s) for s in starts] + [pd.Timestamp(stop)]
    out = []
    for k, (T, T_next) in enumerate(zip(edges[:-1], edges[1:]), start=1):
        fit = df[df.order_ts < T - gap - calib]
        cal = df[(df.order_ts >= T - gap - calib) & (df.order_ts < T - gap)]
        sco = df[(df.order_ts >= T) & (df.order_ts < T_next)]
        model = make_model().fit(fit, fit.is_rto)
        p_cal, p_sco = model.predict_proba(cal)[:, 1], model.predict_proba(sco)[:, 1]
        res = sco[["order_id", "order_ts", "is_rto"]].copy()
        res["fold"], res["raw"] = k, p_sco
        for method in ["platt", "isotonic"]:
            res[method] = fit_calibrator(p_cal, cal.is_rto, method)(p_sco)
        res["n_fit"], res["n_cal"] = len(fit), len(cal)
        out.append(res)
    return pd.concat(out, ignore_index=True)