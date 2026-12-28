"""Audit #2: the old COD blacklist (from July 2025: 384 pincodes + orders over Rs 3,000 had no COD).

Uses the oracle (grading only): for every blocked order we know what would have happened under COD
(rto_if_cod) and under prepaid (rto_if_prepaid), and how the customer really reacted to the block
(policy_response: abandoned or paid_prepaid).

Part A  cost of the old rule: cash with the block vs cash if COD had been allowed, same orders
Part B  is the model blind on blocked orders? (calibration + ranking against the truth)
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.decision.economics import order_economics

ROOT = Path(__file__).resolve().parents[2]


def load_blocked(root=ROOT):
    o = pd.read_parquet(root / "data" / "generated" / "orders_oracle.parquet")
    return o[o.blocked == True].reset_index(drop=True), o


def cost_of_old_rule(blocked, costs):
    """Per blocked order: cash under the old rule (abandoned -> 0; paid prepaid -> prepaid outcome)
    vs cash if COD had been allowed (COD outcome). Returns per-order frame."""
    eco = order_economics(blocked, costs)
    fee = eco.upi_fee_rate * eco.order_value
    rc, rp = blocked.rto_if_cod.astype(bool).to_numpy(), blocked.rto_if_prepaid.astype(bool).to_numpy()
    cod_cash = np.where(rc, -eco.rto_loss, eco.margin_profit - eco.cod_fee)
    paid = (blocked.policy_response == "paid_prepaid").to_numpy()
    rule_cash = np.where(paid, np.where(rp, -(eco.rto_loss + fee), eco.margin_profit - fee), 0.0)
    return pd.DataFrame({"block_reason": blocked.block_reason, "abandoned": ~paid, "would_return_if_cod": rc,
                         "cash_old_rule": rule_cash, "cash_if_cod": cod_cash,
                         "effect_of_rule": rule_cash - cod_cash, "order_value": blocked.order_value})


def summarise_cost(per_order):
    def one(d):
        n = len(d)
        return pd.Series({
            "blocked orders": n,
            "true RTO if COD": d.would_return_if_cod.mean(),
            "customers lost (abandoned)": d.abandoned.mean(),
            "genuine customers lost per 1,000": (d.abandoned & ~d.would_return_if_cod).sum() / n * 1000,
            "cash with old rule per 1,000": d.cash_old_rule.mean() * 1000,
            "cash if COD allowed per 1,000": d.cash_if_cod.mean() * 1000,
            "effect of rule per 1,000": d.effect_of_rule.mean() * 1000,
            "total effect (Rs)": d.effect_of_rule.sum(),
        })
    out = per_order.groupby("block_reason").apply(one)
    out.loc["all blocked"] = one(per_order)
    return out


def innocent_pincodes(oracle, blacklist, since="2025-07-01"):
    """True COD risk of each blacklisted pincode vs all other COD orders (orders that wanted COD after the rule
    started). Uses p_cod, the generator's true probability of RTO IF paid by COD (not p_true, which is the risk
    under the payment actually used, i.e. the PREPAID risk for blocked orders), so a pincode with few orders is
    judged on its real risk, not on a handful of noisy outcomes. Also returns the noisy observed rate."""
    o = oracle[(oracle.order_ts >= since) & (oracle.intended_payment == "COD")]
    bl = o[o.typed_pincode.isin(blacklist)]
    rest = o[~o.typed_pincode.isin(blacklist) & (o.order_value <= 3000)]
    avg = rest.p_cod.mean()
    per_pin = bl.groupby("typed_pincode").agg(orders=("order_id", "size"), true_risk=("p_cod", "mean"),
                                              observed_rto=("rto_if_cod", "mean"))
    return per_pin, avg


def blind_spot(model, features, truth):
    """Model risk vs the truth on orders that have a features row (truth: rows with rto_if_cod, same order)."""
    p = model.predict_proba(features)[:, 1]
    y = truth.rto_if_cod.astype(int).to_numpy()
    return {"orders": len(y), "predicted RTO": p.mean(), "true RTO if COD": y.mean(),
            "gap (true - predicted)": y.mean() - p.mean(), "AUC": roc_auc_score(y, p) if 0 < y.mean() < 1 else np.nan}


def old_rule_vs_engine(features_blocked, truth, p_cod, p_prepaid, costs, reactions, decide_fn, u):
    """On blocked orders that have a features row: the old rule (= prepaid only, A5), plain COD (A1) and our
    engine, all graded by the same simulator with the same random draws. Returns {name: summary}."""
    from src.decision.simulator import simulate, summarise
    eco = order_economics(features_blocked, costs)
    acts = {"old rule (prepaid only)": pd.Series("A5_prepaid_only", index=features_blocked.index),
            "plain COD": pd.Series("A1_allow_cod", index=features_blocked.index),
            "our engine + limits": decide_fn(p_cod, p_prepaid, eco)}
    sims = {k: simulate(a, eco, truth, costs, reactions, u) for k, a in acts.items()}
    good = ~truth.rto_if_cod.astype(bool).to_numpy()
    out = {}
    for k, s in sims.items():
        sm = summarise(s, costs, features_blocked.tier)
        out[k] = {"cash per 1,000": sm["cash_per_1000"], "customers lost": sm["abandonment"],
                  "genuine lost per 1,000": ((~s.proceed.to_numpy()) & good).mean() * 1000,
                  "returns per 1,000": sm["rtos_per_1000"]}
    mix = acts["our engine + limits"].value_counts(normalize=True)
    return pd.DataFrame(out).T, mix


# ---------------------------------------------------------------- Parts C-E
def in_fit_periods(ts, split):
    """True for timestamps inside the train or validation period (the data the final model learned from)."""
    ts = pd.to_datetime(ts)
    inside = lambda a, b: (ts >= pd.Timestamp(a)) & (ts < pd.Timestamp(b) + pd.Timedelta(days=1))
    return inside(*split["train"]) | inside(*split["val"])


def segment_of(orders, oracle, blacklist):
    """'blacklist_pincode', 'high_value' (over Rs 3,000) or 'normal', same order as the old rule checked them."""
    m = orders[["order_id"]].merge(oracle[["order_id", "typed_pincode", "order_value"]], on="order_id", how="left")
    s = np.where(m.typed_pincode.isin(blacklist), "blacklist_pincode",
                 np.where(m.order_value > 3000, "high_value", "normal"))
    return pd.Series(s, index=orders.index, name="segment")


def ipw_weights(fit, oracle, blacklist, split, cap=20.0):
    """Part C. Propensity = share of the orders that WANTED COD in a segment (train + val periods) that ended up
    as labelled COD training rows. Each training row is weighted 1 / propensity (capped, mean 1), so the
    segments the old rule mostly hid count as much as they really were. Returns (weights, propensity table)."""
    seg_fit = segment_of(fit, oracle, blacklist)
    wanted = oracle[(oracle.intended_payment == "COD") & in_fit_periods(oracle.order_ts, split)]
    seg_wanted = segment_of(wanted, oracle, blacklist)
    prop = pd.DataFrame({"wanted COD": seg_wanted.value_counts(), "labelled COD rows": seg_fit.value_counts()})
    prop["propensity"] = prop["labelled COD rows"] / prop["wanted COD"]
    w = (1 / seg_fit.map(prop.propensity)).clip(upper=cap)
    return w / w.mean(), prop


def exploration_rows(feats, blocked, split, share, seed=0):
    """Part D. Simulated exploration: a random `share` of the orders the old rule blocked in the train + val
    periods are let through with COD, so they become labelled COD rows (label = rto_if_cod, from the oracle).
    Only blocked orders that have a features row can be added (the ones who paid online: a fair sample, B3),
    so we draw from them, as many as share x ALL blocked orders. Returns (rows to add, the explored orders)."""
    b = blocked[in_fit_periods(blocked.order_ts, split)]
    n = int(round(share * len(b)))
    pool = feats.merge(b[["order_id", "rto_if_cod"]], on="order_id")
    rows = pool.sample(n, random_state=seed)
    rows = rows.assign(is_rto=rows.rto_if_cod.astype(float), payment_method="COD").drop(columns="rto_if_cod")
    return rows, b.sample(n, random_state=seed)


def holdout(actions, share=0.05, seed=7):
    """Part E. A random `share` of orders get plain COD (A1) whatever the engine says, so the company keeps
    seeing what plain COD does at every risk level. Returns (new actions, holdout mask)."""
    h = np.random.default_rng(seed).random(len(actions)) < share
    return actions.where(~h, "A1_allow_cod"), pd.Series(h, index=actions.index)


def label_coverage(risk, sim, truth, hold, n_bins=10):
    """Part E. Per risk decile: what the company would see after running the engine. 'plain COD seen' = share
    of orders shipped with plain COD (A1), the only clean label for retraining the risk model; 'any COD seen'
    includes A2 / A4 orders, whose outcome was changed by the action. The holdout's observed return rate is
    compared with the truth."""
    d = pd.DataFrame({"decile": pd.qcut(risk, n_bins, labels=range(1, n_bins + 1)), "risk": risk,
                      "true": truth.rto_if_cod.astype(int).to_numpy(),
                      "plain": (sim.action == "A1_allow_cod").to_numpy(),
                      "any_cod": (sim.proceed & ~sim.prepaid).to_numpy(),
                      "hold": np.asarray(hold), "hold_rto": (np.asarray(hold) & sim.returned.to_numpy())})
    g = d.groupby("decile", observed=True).agg(orders=("risk", "size"), predicted=("risk", "mean"),
                                                 true_rto_if_cod=("true", "mean"), plain_cod_seen=("plain", "mean"),
                                                 any_cod_seen=("any_cod", "mean"), holdout_orders=("hold", "sum"),
                                                 hold_rto=("hold_rto", "sum"))
    g["holdout estimate"] = g.hold_rto / g.holdout_orders
    return g.drop(columns="hold_rto")