"""Policies to compare, all graded by the same simulator.

Each policy turns a risk score into one action per order:
  - allow_all        : A1 for everyone
  - cordon_thresholds: CORDON's published rule on its own score: approve < 0.29 <= flag < 0.47 <= block
                       (flag -> A2 confirmation, block -> A5 prepaid only)
  - engine           : our decision engine on any calibrated risk score (rule-based, LR, EBM, CatBoost, oracle)
"""
import numpy as np
import pandas as pd

from src.decision.engine import decide


def allow_all(index):
    return pd.Series("A1_allow_cod", index=index)


def cordon_thresholds(score, approve_below=0.29, block_from=0.47):
    s = np.asarray(score)
    act = np.where(s < approve_below, "A1_allow_cod", np.where(s < block_from, "A2_confirmation", "A5_prepaid_only"))
    return pd.Series(act, index=getattr(score, "index", None))


def engine(score, p_prepaid, eco, costs):
    return decide(score, p_prepaid, eco, costs).action


def paired_bootstrap(cash_a, cash_b, n_boot=1000, seed=0):
    """Mean difference (a - b) per 1,000 orders and its 95% CI; both graded on the same orders and draws."""
    d = np.asarray(cash_a) - np.asarray(cash_b)
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]) * 1000
    return d.mean() * 1000, np.percentile(means, 2.5), np.percentile(means, 97.5)