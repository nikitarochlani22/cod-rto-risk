"""The whole decision in one place: feature row(s) in -> risk, action and a reason sentence out.

Used by the stress tests now and by the API next. Everything it needs is built once, offline:

    python -m src.decision.pipeline        (after python -m src.models.train)

saves models/prepaid.joblib (prepaid RTO model, train + val prepaid orders) and models/input_bounds.json
(the smallest and largest value of every numeric feature in the train + val data).

Safety rules for live traffic:
  - a missing column, a blank value or an impossible tier -> a clear ValueError (never a silent guess)
  - numbers outside the range seen in training are clipped to it (a Rs 10 lakh order is scored like the
    largest order seen in training), so one strange value cannot produce a nonsense score
  - unseen categories (a new courier, category or traffic source) are scored as "none of the known ones"
  - holdout: a fixed share of orders get plain COD whatever the engine says (Audit #2). Which orders is
    decided by a hash of the order id, so the same order always lands in the same group.
"""
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.decision.economics import load_costs, order_economics
from src.decision.engine import abandon_rates, expected_profit
from src.decision.explain import explain_decisions
from src.decision.limits import STRICT
from src.decision.prepaid import fit_prepaid_model
from src.features.build import CATEGORICAL, NUMERIC
from src.models.predict import band, load_model, used_columns

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"


def in_holdout(order_ids, share):
    """Same order id -> same answer, on every machine and every run."""
    cut = int(share * 10_000)
    return np.array([int(hashlib.sha256(str(i).encode()).hexdigest(), 16) % 10_000 < cut for i in order_ids])


class DecisionPipeline:
    def __init__(self, model, prepaid_model, costs, limits, bounds):
        self.model, self.prepaid_model, self.costs, self.limits, self.bounds = model, prepaid_model, costs, limits, bounds
        self.needed = sorted(set(used_columns(model)) | set(used_columns(prepaid_model)))
        by_tier = limits.get("lam_abandon_by_tier") or {}
        self.lam_by_tier = {int(k): float(v) for k, v in by_tier.items()}
        self.holdout_share = float(limits.get("holdout_share", 0.0))

    @classmethod
    def load(cls, root=ROOT):
        models = Path(root) / "models"
        for f in ["lr_final.joblib", "prepaid.joblib", "input_bounds.json"]:
            if not (models / f).exists():
                raise FileNotFoundError(f"models/{f} not found: run  python -m src.models.train  then  python -m src.decision.pipeline")
        limits = yaml.safe_load(open(Path(root) / "config" / "limits.yaml", encoding="utf-8"))
        return cls(load_model(models / "lr_final.joblib"), joblib.load(models / "prepaid.joblib"),
                   load_costs(Path(root) / "config" / "costs.yaml"), limits,
                   json.loads((models / "input_bounds.json").read_text(encoding="utf-8")))

    def clean(self, orders):
        """Check and tidy the input. Returns (clean copy, list of columns that were clipped per order)."""
        X = orders.copy()
        missing = [c for c in self.needed if c not in X.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        blank = [c for c in self.needed if X[c].isna().any()]
        if blank:
            raise ValueError(f"blank values in: {blank}")
        if not X["tier"].isin([1, 2, 3]).all():
            raise ValueError(f"tier must be 1, 2 or 3, got {sorted(set(X['tier']) - {1, 2, 3})}")
        clipped = pd.Series([[] for _ in range(len(X))], index=X.index)
        for c in [c for c in self.needed if c in NUMERIC]:
            lo, hi = self.bounds[c]
            v = pd.to_numeric(X[c], errors="raise").astype(float)
            out = (v < lo) | (v > hi)
            for i in X.index[out]:
                clipped[i] = clipped[i] + [c]
            X[c] = v.clip(lo, hi)
        for c in [c for c in self.needed if c in CATEGORICAL]:
            X[c] = X[c].astype(str)
        if "order_value" not in X.columns:
            X["order_value"] = np.expm1(X["log_order_value"])
        return X, clipped

    def decide(self, orders, explain=True, holdout_share=None):
        """One row per order: risk, risk band, prepaid risk, action, holdout flag, expected gain vs plain COD,
        clipped columns and (optionally) the reason sentence."""
        X, clipped = self.clean(orders)
        p = self.model.predict_proba(X)[:, 1]
        q = self.prepaid_model.predict_proba(X)[:, 1]
        eco = order_economics(X, self.costs)
        ep = expected_profit(p, q, eco, self.costs)
        lam_default = float(self.limits["lam_abandon"])
        lam = X["tier"].astype(int).map(lambda t: self.lam_by_tier.get(t, lam_default)).to_numpy(dtype=float)
        score = ep.copy()
        for a, rate in abandon_rates(self.costs).items():
            score[a] -= rate * lam
        for a in STRICT:
            score.loc[X["tier"].to_numpy() == 3, a] -= float(self.limits["lam_tier3"])
        action = score.idxmax(axis=1)
        share = self.holdout_share if holdout_share is None else holdout_share
        ids = X["order_id"] if "order_id" in X.columns else X.index.astype(str)
        hold = in_holdout(ids, share) if share > 0 else np.zeros(len(X), bool)
        action = action.where(~hold, "A1_allow_cod")
        out = pd.DataFrame({"risk": p, "risk_band": [band(v) for v in p], "prepaid_risk": q, "action": action,
                            "holdout": hold, "gain_vs_cod": [ep.loc[i, a] - ep.loc[i, "A1_allow_cod"] for i, a in action.items()],
                            "clipped": clipped,
                            "action_values": [{a: float(ep.loc[i, a]) for a in ep.columns} for i in ep.index]},
                           index=X.index)
        if "order_id" in X.columns:
            out.insert(0, "order_id", X["order_id"].values)
        if explain:
            out["explanation"] = explain_decisions(self.model, X, action, eco, ep.add_prefix("ep_"))
        return out


def build(root=ROOT):
    """Fit the prepaid model and the input bounds from train + val, save both next to the final model."""
    feats = pd.read_parquet(Path(root) / "data" / "interim" / "features.parquet")
    models = Path(root) / "models"
    joblib.dump(fit_prepaid_model(feats), models / "prepaid.joblib")
    fit = feats[feats.split.isin(["train", "val"])]
    bounds = {c: [float(fit[c].min()), float(fit[c].max())] for c in NUMERIC}
    (models / "input_bounds.json").write_text(json.dumps(bounds, indent=1), encoding="utf-8")
    return bounds


if __name__ == "__main__":
    b = build()
    print(f"saved models/prepaid.joblib and models/input_bounds.json ({len(b)} numeric features)")