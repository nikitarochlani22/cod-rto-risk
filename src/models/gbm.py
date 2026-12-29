"""CatBoost: the non-linear challenger.

Rows must be sorted by order time: with has_time=True CatBoost's built-in category
statistics for a row only use rows that come before it.
"""
import numpy as np
from catboost import CatBoostClassifier, Pool

from src.features.build import CATEGORICAL, FEATURES

DECOYS = ["decoy_noise_1", "decoy_noise_2"]


def add_decoys(df, seed=0):
    rng = np.random.default_rng(seed)
    out = df.copy()
    for c in DECOYS:
        out[c] = rng.normal(size=len(out))
    return out


def make_pool(df, cols, cat_cols, label=True):
    X = df[cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return Pool(X, df["is_rto"].astype(int) if label else None, cat_features=cat_cols)


def fit_catboost(tr, va, cols=None, cat_cols=None, params=None, verbose=False):
    cols = cols or FEATURES
    cat_cols = [c for c in (cat_cols or CATEGORICAL) if c in cols]
    tr = tr.sort_values("order_ts", kind="stable")
    p = dict(iterations=2000, learning_rate=0.08, depth=6, loss_function="Logloss",
             eval_metric="Logloss", od_type="Iter", od_wait=100, has_time=True,
             random_seed=0, thread_count=-1, allow_writing_files=False)
    p.update(params or {})
    model = CatBoostClassifier(**p)
    model.fit(make_pool(tr, cols, cat_cols), eval_set=make_pool(va, cols, cat_cols),
              use_best_model=True, verbose=verbose)
    model.cols_, model.cat_cols_ = cols, cat_cols
    return model


def predict(model, df):
    return model.predict_proba(make_pool(df, model.cols_, model.cat_cols_, label=False))[:, 1]