"""Reason codes must be exact, complete and worded for every feature."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.special import logit

from src.features.build import FEATURES
from src.models.logreg import make_lr_model
from src.models.reasons import FEATURE_GROUP, _phrase, lr_contributions, reason_codes, remember_train_mean

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "interim" / "features.parquet"


def test_every_feature_has_a_group():
    assert set(FEATURES) <= set(FEATURE_GROUP), set(FEATURES) - set(FEATURE_GROUP)


@pytest.mark.skipif(not FEATS.exists(), reason="run notebook 04 first")
def test_contributions_are_exact_and_worded():
    df = pd.read_parquet(FEATS)
    df = df[(df.payment_method == "COD") & df.is_rto.notna()]
    tr = df[df.split == "train"].sample(20_000, random_state=0)
    va = df[df.split == "val"].sample(500, random_state=0)
    lr = remember_train_mean(make_lr_model(0.1).fit(tr, tr.is_rto), tr)
    contrib, base = lr_contributions(lr, va)
    assert np.allclose(base + contrib.sum(axis=1), logit(lr.predict_proba(va)[:, 1]), atol=1e-8)
    for f in FEATURES:                                   # every feature has plain wording
        assert _phrase(f, va.iloc[0]) != f
    rc = reason_codes(lr, va)
    assert rc.raises_risk.map(len).max() <= 3