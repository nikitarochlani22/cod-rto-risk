"""Address risk score: a text model that reads the address and outputs P(RTO).

TF-IDF (word + character n-grams) -> logistic regression, built TIME-ORDERED and OUT-OF-FOLD:
the orders of each calendar month are scored by a model trained only on COD orders that had
MATURED before that month started (order time + mature_days). No order is ever scored by a
model that saw its own label or anything after it. The first months, with too little history,
get the fixed prior.

Result (week 5): no gain on generated data (template addresses are already captured by the
rule-based address features), but better than a simple rule on the assignment sample
(0.605 vs 0.579). Kept as an experiment, not used in the main model.

Speed: liblinear solver, capped vocabularies, and at most the latest `max_train` matured
orders per month keep a full run to a few minutes. (TruncatedSVD from the original plan was
tested and dropped: same validation AUC, slower.)
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline, make_union


def make_address_model():
    text = make_union(
        TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=30_000, sublinear_tf=True),
        TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=5, max_features=10_000, sublinear_tf=True),
    )
    return make_pipeline(text, LogisticRegression(solver="liblinear", max_iter=200))


def clean_address(s):
    return s.astype(str).str.strip().str.lower()


def address_risk_oof(orders, mature_days=16, min_train=20_000, prior=0.25, max_train=100_000):
    """orders: logged orders with order_id, order_ts, payment_method, is_rto, address.
    Returns a Series indexed like `orders` with the time-ordered out-of-fold score."""
    df = orders[["order_ts", "payment_method", "is_rto", "address"]].copy()
    df["addr"] = clean_address(df["address"])
    month = df["order_ts"].dt.to_period("M")
    score = pd.Series(prior, index=df.index, dtype=float)
    labelled = df[(df["payment_method"] == "COD") & df["is_rto"].notna()]
    ready_at = labelled["order_ts"] + pd.Timedelta(days=mature_days)
    for m in sorted(month.unique()):
        start = m.start_time
        train = labelled[ready_at < start]                       # matured before this month began
        train = train.tail(max_train)                            # latest matured orders only: keeps it fast
        if len(train) < min_train:
            continue                                             # too little history: keep the prior
        model = make_address_model().fit(train["addr"], train["is_rto"].astype(int))
        rows = month == m
        score[rows] = model.predict_proba(df.loc[rows, "addr"])[:, 1]
    return score