"""Split, label and boundary tests. Run: python -m pytest tests -q"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import roc_auc_score

from src.features.build import CATEGORICAL, FEATURES, NUMERIC

ROOT = Path(__file__).resolve().parents[1]
LOGGED = ROOT / "data" / "generated" / "orders_logged.parquet"
FEATS = ROOT / "data" / "interim" / "features.parquet"
HIDDEN = {"hidden_type", "address_type", "address_changed", "is_duplicate", "pincode_typo", "home_pincode",
          "p_true", "p_cod", "p_prepaid", "rto_if_cod", "rto_if_prepaid", "is_rto_true", "true_status",
          "known_if_rto", "known_if_delivered", "attempts_if_rto", "attempts_if_delivered", "reason_if_rto",
          "intended_payment", "blocked", "block_reason", "policy_response", "logged"}


def _split_cfg():
    with open(ROOT / "config" / "split.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def feats():
    if not FEATS.exists():
        pytest.skip("run notebook 04 (F1) first")
    return pd.read_parquet(FEATS)


def test_splits_are_ordered_and_gaps_cover_the_label_delay():
    cfg = _split_cfg()
    s, gap = cfg["splits"], pd.Timedelta(days=cfg["label_delay_days"])
    tr_end, va_start = pd.Timestamp(s["train"][1]), pd.Timestamp(s["val"][0])
    va_end, te_start = pd.Timestamp(s["val"][1]), pd.Timestamp(s["test"][0])
    assert pd.Timestamp(s["train"][0]) < tr_end < va_start < va_end < te_start < pd.Timestamp(s["test"][1])
    assert va_start - tr_end > gap and te_start - va_end > gap, "gap shorter than the longest label delay"


def test_each_order_is_in_exactly_one_split(feats):
    assert feats["order_id"].is_unique
    assert set(feats["split"]) <= {"train", "gap", "val", "test", "too_recent"}


@pytest.mark.skipif(not LOGGED.exists(), reason="run python -m src.generator.run first")
def test_train_and_val_labels_were_known_before_the_next_period():
    logged = pd.read_parquet(LOGGED)
    s = _split_cfg()["splits"]
    for name, next_start in [("train", s["val"][0]), ("val", s["test"][0])]:
        lo, hi = pd.Timestamp(s[name][0]), pd.Timestamp(s[name][1]) + pd.Timedelta(days=1)
        part = logged[(logged.order_ts >= lo) & (logged.order_ts < hi)]
        assert part["is_rto"].notna().all(), f"{name} has unknown labels"
        assert (part["outcome_known_at"] < pd.Timestamp(next_start)).all(), f"{name} label known only after {next_start}"


def test_modelling_splits_have_no_unknown_labels(feats):
    used = feats[feats["split"].isin(["train", "val", "test"])]
    assert used["is_rto"].notna().all()


@pytest.mark.skipif(not LOGGED.exists(), reason="run python -m src.generator.run first")
def test_logged_file_has_no_hidden_truth():
    cols = set(pd.read_parquet(LOGGED).columns)
    assert not cols & HIDDEN, f"oracle columns in the logged file: {cols & HIDDEN}"


def test_feature_table_has_no_hidden_truth(feats):
    assert not set(feats.columns) & HIDDEN
    assert set(FEATURES) <= set(feats.columns)


def test_no_single_feature_is_too_good_to_be_true(feats):
    """A single honest feature cannot come close to the label. AUC above 0.95 means leakage."""
    tr = feats[(feats["split"] == "train") & (feats["payment_method"] == "COD")]
    for c in NUMERIC:
        auc = roc_auc_score(tr["is_rto"], tr[c])
        assert max(auc, 1 - auc) < 0.95, f"{c} has AUC {auc:.3f}: suspicious"


def test_features_are_finite(feats):
    assert np.isfinite(feats[NUMERIC].to_numpy(float)).all()
    assert feats[CATEGORICAL].notna().all().all()


def test_model_code_never_reads_the_oracle():
    """Only the generator, audits and evaluation may open orders_oracle.parquet."""
    offenders = []
    for folder in ["src/features", "src/models", "api"]:
        for py in (ROOT / folder).rglob("*.py"):
            if "orders_oracle" in py.read_text(encoding="utf-8"):
                offenders.append(str(py.relative_to(ROOT)))
    assert not offenders, f"oracle read in model code: {offenders}"