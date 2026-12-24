"""Prepaid RTO risk: how often an order still comes back when it is paid online.

Needed for A3 (customers who switch to UPI) and A5 (prepaid only). Estimated from LOGGED
prepaid orders (train + val only), never from the oracle. Same pipeline as the main model,
fitted on prepaid rows: prepaid RTO is rare (~2.6%) and higher in tier 3 and for bad addresses.
"""
import pandas as pd

from src.models.logreg import make_lr_model


def fit_prepaid_model(features, C=0.1):
    pre = features[(features.payment_method == "PREPAID") & features.is_rto.notna()
                   & features.split.isin(["train", "val"])]
    return make_lr_model(C).fit(pre, pre.is_rto)


def prepaid_risk(model, orders):
    return pd.Series(model.predict_proba(orders)[:, 1], index=orders.index, name="p_prepaid")