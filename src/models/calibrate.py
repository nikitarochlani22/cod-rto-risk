"""Calibration fitted directly on a held-out period's predictions (works in any scikit-learn version).

    cal = fit_calibrator(p_val, y_val, method="platt" | "isotonic")
    p_calibrated = cal(p_new)
"""
import numpy as np
from sklearn.isotonic import IsotonicRegression

from .baselines import make_logreg


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p)).reshape(-1, 1)


def fit_calibrator(p, y, method="platt"):
    if method == "platt":
        lr = make_logreg(C=1e6, max_iter=1000).fit(_logit(p), np.asarray(y, int))
        return lambda q: lr.predict_proba(_logit(q))[:, 1]
    if method == "isotonic":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1 - 1e-4).fit(np.asarray(p, float), np.asarray(y, float))
        return lambda q: iso.predict(np.asarray(q, float))
    raise ValueError(method)