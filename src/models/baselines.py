"""Baselines: simple competitors every model must beat.

Rule scores (counts, yes/no) are turned into probabilities with the RTO rate of each
score value on the TRAIN period, so they can be compared on log-loss, Brier and ECE too.
"""
import inspect

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RAPID_REPEAT_MINUTES = 60


def make_logreg(C=1.0, **kw):
    """LogisticRegression that works across scikit-learn versions
    (newer versions replace C with alpha = 1 / C)."""
    params = inspect.signature(LogisticRegression).parameters
    if "alpha" in params:
        return LogisticRegression(alpha=1.0 / C, **kw)
    return LogisticRegression(C=C, **kw)


def rates_from_train(train_score, train_y, other_score):
    """Turn a discrete score into a probability: RTO rate of that score value on train."""
    rate = pd.Series(np.asarray(train_y, float)).groupby(np.asarray(train_score)).mean()
    return pd.Series(np.asarray(other_score)).map(rate).fillna(float(np.mean(train_y))).to_numpy()


def legacy_rule(df, blacklist, max_cod_value=3000):
    """1 if the company's old rule would block COD: blacklisted pincode or order above Rs 3,000."""
    return (df["typed_pincode"].isin(set(blacklist)) | (df["order_value"] > max_cod_value)).astype(int).to_numpy()


def risk_flag_count(f):
    """Count of 9 warning signs from the EDA."""
    flags = [
        f["addr_short"] == 1,
        f["tier"] == 3,
        f["guest_checkout"] == 1,
        f["new_account_30d"] == 1,
        f["night_1_4"] == 1,
        f["multi_size"] == 1,
        f["log_mins_since_prev_order"] <= np.log1p(RAPID_REPEAT_MINUTES),
        f["phone_valid"] == 0,
        f["utm_source"] == "meta_ads",
    ]
    return np.sum(np.column_stack(flags), axis=1)


CORDON_NUMERIC = ["order_value", "discount_pct", "num_items", "hour"]
CORDON_CATEGORICAL = ["category", "coupon_used", "tier"]


def cordon_style_model(C=0.1):
    """CORDON-style: regularised logistic regression on raw order inputs only
    (no history, velocity or address features), scaled inside the pipeline."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), CORDON_NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CORDON_CATEGORICAL),
    ])
    return make_pipeline(prep, make_logreg(C=C, max_iter=1000))