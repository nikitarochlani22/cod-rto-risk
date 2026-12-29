"""XGBoost: a second gradient-boosted-tree challenger (robustness check for the CatBoost finding).

Default settings + early stopping on a held-out month, like CatBoost. Categories (category,
traffic source, courier) use XGBoost's native categorical support, with the category list fixed
from the training data so unseen values at scoring time are treated as missing.
"""
import pandas as pd
import xgboost as xgb

from src.features.build import CATEGORICAL, FEATURES


def _frame(df, cols, cats):
    X = df[cols].copy()
    for c in CATEGORICAL:
        if c in X:
            v = X[c].astype(str)
            X[c] = pd.Categorical(v.where(v.isin(cats[c])), categories=cats[c])   # unseen values -> missing
    return X


def fit_xgboost(tr, es, cols=None, params=None):
    """tr: training orders, es: early-stopping orders (must not overlap tr). Returns a fitted model."""
    cols = cols or FEATURES
    cats = {c: sorted(tr[c].astype(str).unique()) for c in CATEGORICAL if c in cols}
    p = dict(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
             tree_method="hist", enable_categorical=True, max_cat_to_onehot=16, early_stopping_rounds=100,
             eval_metric="logloss", n_jobs=-1, random_state=0)
    p.update(params or {})
    model = xgb.XGBClassifier(**p)
    model.fit(_frame(tr, cols, cats), tr.is_rto.astype(int), eval_set=[(_frame(es, cols, cats), es.is_rto.astype(int))], verbose=False)
    model.cols_, model.cats_ = cols, cats
    return model


def predict_xgb(model, df):
    return model.predict_proba(_frame(df, model.cols_, model.cats_))[:, 1]