"""One scorer for every model, so comparisons are fair.

    from src.models.evaluate import score, score_table
    score(y, p, ceiling_auc=0.79)  -> dict of metrics
"""
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score


def ece(y, p, bins=10):
    """Expected calibration error over equal-size risk groups (deciles):
    the size-weighted average gap between predicted and actual RTO rate."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    order = np.argsort(p)
    groups = np.array_split(order, bins)
    return float(sum(len(g) * abs(p[g].mean() - y[g].mean()) for g in groups) / len(p))


def score(y, p, ceiling_auc=None):
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    base = y.mean()
    auc = roc_auc_score(y, p)
    pr = average_precision_score(y, p)
    brier = brier_score_loss(y, p)
    out = {
        "roc_auc": auc,
        "pr_auc": pr,
        "pr_lift": pr / base,
        "log_loss": log_loss(y, p),
        "brier": brier,
        "brier_skill": 1 - brier / (base * (1 - base)),
        "ece": ece(y, p),
    }
    if ceiling_auc is not None:
        out["share_of_ceiling"] = (auc - 0.5) / (ceiling_auc - 0.5)
    return out


def score_table(y, preds, ceiling_auc=None):
    """preds: {name: probabilities}. Returns one row per model."""
    rows = {name: score(y, p, ceiling_auc) for name, p in preds.items()}
    return pd.DataFrame(rows).T.round(4)