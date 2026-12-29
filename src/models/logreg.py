"""Logistic regression: the explainable model.

Uses the features marked `lr: true` in config/feature_manifest.yaml.
One pipeline, fitted on TRAIN only: one-hot for categories, splines for a few curved
numbers, scaling for the rest. Weights can be read as a scorecard.
"""
from pathlib import Path

import yaml
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, SplineTransformer, StandardScaler

from src.features.build import CATEGORICAL
from .baselines import make_logreg

ROOT = Path(__file__).resolve().parents[2]
SPLINE_FEATURES = ["distance_km", "log_order_value", "log_account_age_days"]   # risk may bend, not rise in a line


def lr_features():
    with open(ROOT / "config" / "feature_manifest.yaml", encoding="utf-8") as f:
        manifest = yaml.safe_load(f)["features"]
    return [name for name, e in manifest.items() if e["lr"]]


def make_lr_model(C=0.1, exclude=()):
    cols = [c for c in lr_features() if c not in set(exclude)]
    cats = [c for c in cols if c in CATEGORICAL]
    splines = [c for c in SPLINE_FEATURES if c in cols]
    plain = [c for c in cols if c not in cats and c not in splines]
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
        ("spline", make_pipeline(StandardScaler(), SplineTransformer(n_knots=5, degree=3)), splines),
        ("num", StandardScaler(), plain),
    ])
    return make_pipeline(prep, make_logreg(C=C, max_iter=2000))