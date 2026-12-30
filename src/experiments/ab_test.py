"""WhatsApp confirmation (A2) A/B test: design helpers, analysis, and a mock run in the simulator.

Why this test: the sensitivity analysis (notebook 09, S5) found the WhatsApp effect is the assumption that moves
the headline most (Rs 9,299 swing per 1,000 orders), and it is a guess (costs.yaml: 95% confirm, RTO x0.70).

Design (see reports/ab_test_plan.md):
  eligible   orders where the live engine picks A2 and that are not in the 5% holdout
  unit       the CUSTOMER (hash of customer id + salt), so a repeat customer always sees the same arm
  arms       control = plain COD (A1), treatment = WhatsApp confirmation (A2), 50/50
  primary    cash profit per eligible order (walk-aways count as Rs 0, so the cost of lost customers is inside)
  secondary  walk-away rate, RTO per eligible order, RTO rate of shipped orders, by tier
  readout    the two numbers the engine needs: accept rate (share who go ahead) and RTO multiplier
             (RTO rate of shipped treatment orders / RTO rate of control orders)
"""
import hashlib

import numpy as np
import pandas as pd
from scipy import stats

from src.decision.simulator import simulate


# ---------- design ----------
def assign(unit_ids, salt="ab-whatsapp-v1", treatment_share=0.5):
    """'treatment' or 'control' for each unit; same id + salt -> same arm, on every machine."""
    cut = int(treatment_share * 10_000)
    arm = [("treatment" if int(hashlib.sha256(f"{salt}:{u}".encode()).hexdigest(), 16) % 10_000 < cut else "control")
           for u in unit_ids]
    return pd.Series(arm, index=getattr(unit_ids, "index", None))


def n_per_arm_proportions(p_control, p_treatment, alpha=0.05, power=0.8):
    """Orders per arm to detect p_control -> p_treatment (two-sided z-test of two proportions)."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    pbar = (p_control + p_treatment) / 2
    num = (za * np.sqrt(2 * pbar * (1 - pbar)) + zb * np.sqrt(p_control * (1 - p_control) + p_treatment * (1 - p_treatment))) ** 2
    return int(np.ceil(num / (p_control - p_treatment) ** 2))


def n_per_arm_mean(sd, delta, alpha=0.05, power=0.8):
    """Orders per arm to detect a difference `delta` in a mean whose per-order SD is `sd`."""
    za, zb = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    return int(np.ceil(2 * (za + zb) ** 2 * sd ** 2 / delta ** 2))


# ---------- analysis ----------
def _diff_prop(x1, n1, x0, n0, z=1.96):
    p1, p0 = x1 / n1, x0 / n0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    return p1 - p0, p1 - p0 - z * se, p1 - p0 + z * se


def analyse(d, n_boot=1000, seed=0):
    """d: one row per eligible order with arm, proceed, returned, cash (and optionally tier).
    Returns (per-arm table, effects table, engine readout)."""
    T, C = d[d.arm == "treatment"], d[d.arm == "control"]
    arms = pd.DataFrame({name: {"orders": len(g), "walked away": 1 - g.proceed.mean(),
                                "RTO per eligible order": g.returned.mean(),
                                "RTO rate of shipped": g.returned.sum() / max(g.proceed.sum(), 1),
                                "cash per order": g.cash.mean()} for name, g in [("control", C), ("treatment", T)]}).T
    eff = {}
    eff["walked away"] = _diff_prop((~T.proceed).sum(), len(T), (~C.proceed).sum(), len(C))
    eff["RTO per eligible order"] = _diff_prop(T.returned.sum(), len(T), C.returned.sum(), len(C))
    eff["RTO rate of shipped"] = _diff_prop(T.returned.sum(), T.proceed.sum(), C.returned.sum(), C.proceed.sum())
    dm = T.cash.mean() - C.cash.mean()
    se = np.sqrt(T.cash.var() / len(T) + C.cash.var() / len(C))
    eff["cash per order"] = (dm, dm - 1.96 * se, dm + 1.96 * se)
    effects = pd.DataFrame(eff, index=["difference", "ci_low", "ci_high"]).T
    effects["p_value"] = [np.nan, np.nan, np.nan, 2 * stats.norm.sf(abs(dm / se))]

    # engine readout: accept rate and RTO multiplier, with bootstrap intervals
    rng = np.random.default_rng(seed)
    tp, tr, cr = T.proceed.to_numpy(), T.returned.to_numpy(), C.returned.to_numpy()
    def mult(tp_, tr_, cr_):
        return (tr_.sum() / max(tp_.sum(), 1)) / max(cr_.mean(), 1e-9)
    bs_a, bs_m = [], []
    for _ in range(n_boot):
        i, j = rng.integers(0, len(T), len(T)), rng.integers(0, len(C), len(C))
        bs_a.append(tp[i].mean()); bs_m.append(mult(tp[i], tr[i], cr[j]))
    readout = pd.DataFrame({"estimate": [tp.mean(), mult(tp, tr, cr)],
                            "ci_low": [np.quantile(bs_a, .025), np.quantile(bs_m, .025)],
                            "ci_high": [np.quantile(bs_a, .975), np.quantile(bs_m, .975)]},
                           index=["accept_rate", "rto_multiplier"])
    return arms, effects, readout


def by_tier(d):
    """Cash per order and walk-aways by tier and arm (look, do not decide: tiers are too small for their own test)."""
    g = d.groupby(["tier", "arm"]).agg(orders=("cash", "size"), cash_per_order=("cash", "mean"),
                                       walked_away=("proceed", lambda s: 1 - s.mean()),
                                       rto_per_order=("returned", "mean"))
    return g.unstack("arm")


# ---------- truth and mock runs (simulator only) ----------
def expected_outcomes(action, truth, reactions):
    """Expected proceed, return and (for A1/A2) cash per order under `action`, from the simulator's own reaction
    table and the oracle outcome of each order. This is the TRUE effect the mock test should recover."""
    typ, rto = truth.hidden_type.to_numpy(), truth.rto_if_cod.to_numpy().astype(bool)
    go = np.zeros(len(typ)); still = np.zeros(len(typ))
    for t in np.unique(typ):
        r, m = reactions[action][t], typ == t
        go[m] = np.where(rto[m], r["go_if_rto"], r["go_if_deliver"])
        still[m] = r["still_rto"]
    ret = go * rto * still
    return go, ret


def true_effect(eco, truth, costs, reactions):
    """True A2-vs-A1 differences on these orders (cash per order, walk-aways, accept rate, RTO multiplier)."""
    margin = (eco.margin_profit - eco.cod_fee).to_numpy(); loss = eco.rto_loss.to_numpy()
    out = {}
    for a in ["A1_allow_cod", "A2_confirmation"]:
        go, ret = expected_outcomes(a, truth, reactions)
        cash = (go - ret) * margin - ret * loss - (costs["actions"]["A2_confirmation"]["extra_cost"] if a == "A2_confirmation" else 0)
        out[a] = {"go": go.mean(), "ret": ret.mean(), "cash": cash.mean()}
    t, c = out["A2_confirmation"], out["A1_allow_cod"]
    return {"cash per order": t["cash"] - c["cash"], "walked away": (1 - t["go"]) - (1 - c["go"]),
            "accept_rate": t["go"], "rto_multiplier": (t["ret"] / t["go"]) / c["ret"]}


def mock_experiment(eligible, eco, truth, costs, reactions, seed, unit_col="customer_id", aa=False):
    """One simulated A/B test on the eligible orders: fresh random arms (salt) and fresh customer reactions (draws).
    aa=True runs an A/A test (both arms get plain COD) to check the false-positive rate."""
    arm = assign(eligible[unit_col], salt=f"mock-{seed}")
    act = pd.Series(np.where((arm == "treatment") & (not aa), "A2_confirmation", "A1_allow_cod"), index=eligible.index)
    u = np.random.default_rng(10_000 + seed).random((len(eligible), 3))
    sim = simulate(act, eco, truth, costs, reactions, u)
    return sim.assign(arm=arm.to_numpy(), tier=eligible.tier.to_numpy())


def run_mocks(eligible, costs, reactions, n_per_arm, n_mocks=200, aa=False, eco_fn=None, seed0=0):
    """Repeat the whole A/B test many times on random samples of 2 x n_per_arm eligible orders.
    Each mock: a fresh sample, fresh arms, fresh customer reactions; the truth is computed on the same sample.
    Returns one row per mock: estimates, intervals, truth, and whether the interval caught the truth."""
    from src.decision.economics import order_economics
    rows = []
    for s in range(seed0, seed0 + n_mocks):
        rng = np.random.default_rng(s)
        smp = eligible.iloc[rng.choice(len(eligible), min(2 * n_per_arm, len(eligible)), replace=False)].reset_index(drop=True)
        eco = order_economics(smp, costs)
        truth = smp[["hidden_type", "rto_if_cod", "rto_if_prepaid"]]
        d = mock_experiment(smp, eco, truth, costs, reactions, s, aa=aa)
        _, eff, ro = analyse(d, n_boot=300, seed=s)
        tru = true_effect(eco, truth, costs, reactions) if not aa else {"cash per order": 0.0, "accept_rate": 1.0, "rto_multiplier": 1.0}
        c = eff.loc["cash per order"]
        rows.append({"mock": s, "cash_diff": c.difference, "cash_lo": c.ci_low, "cash_hi": c.ci_high, "p_value": c.p_value,
                     "true_cash_diff": tru["cash per order"],
                     "accept": ro.loc["accept_rate", "estimate"], "accept_lo": ro.loc["accept_rate", "ci_low"],
                     "accept_hi": ro.loc["accept_rate", "ci_high"], "true_accept": tru["accept_rate"],
                     "mult": ro.loc["rto_multiplier", "estimate"], "mult_lo": ro.loc["rto_multiplier", "ci_low"],
                     "mult_hi": ro.loc["rto_multiplier", "ci_high"], "true_mult": tru["rto_multiplier"]})
    r = pd.DataFrame(rows)
    r["cash_caught"] = (r.cash_lo <= r.true_cash_diff) & (r.true_cash_diff <= r.cash_hi)
    r["accept_caught"] = (r.accept_lo <= r.true_accept) & (r.true_accept <= r.accept_hi)
    r["mult_caught"] = (r.mult_lo <= r.true_mult) & (r.true_mult <= r.mult_hi)
    r["significant"] = r.p_value < 0.05
    return r
