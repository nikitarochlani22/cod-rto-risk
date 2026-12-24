"""The saved final model: trained only on the past, reproducible, and safe to call."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "lr_final.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="run  python -m src.models.train  first")


@pytest.fixture(scope="module")
def model():
    from src.models.predict import load_model
    return load_model()


@pytest.fixture(scope="module")
def feats():
    return pd.read_parquet(ROOT / "data" / "interim" / "features.parquet")


def test_trained_only_before_test_period(model):
    test_start = yaml.safe_load(open(ROOT / "config" / "split.yaml", encoding="utf-8"))["splits"]["test"][0]
    assert model.meta_["trained_on"]["to"] < test_start


def test_preprocessing_fitted_on_training_data_only(model, feats):
    """The scaler's averages must equal the TRAIN+VAL averages, not ones that include test orders."""
    fit = feats[(feats.payment_method == "COD") & feats.is_rto.notna() & feats.split.isin(["train", "val"])]
    name, scaler, cols = [t for t in model[0].transformers_ if t[0] == "num"][0]
    assert np.allclose(scaler.mean_, fit[cols].mean().values, rtol=1e-9, atol=1e-12)


def test_predict_reproduces_training_run(model, feats):
    """predict.py on 100 saved test orders gives exactly the scores computed at training time."""
    from src.models.predict import predict_orders
    check = pd.read_parquet(ROOT / "models" / "check_orders.parquet")
    X = feats.set_index("order_id").loc[check.order_id].reset_index()
    out = predict_orders(model, X, with_reasons=False)
    assert np.allclose(out.risk.values, check.risk.values, atol=1e-12)


def test_output_is_safe(model, feats):
    from src.models.predict import predict_orders
    X = feats[feats.split == "test"].sample(200, random_state=0)
    out = predict_orders(model, X)
    assert out.risk.between(0, 1).all()
    assert out.risk_band.isin(["low", "medium", "high", "very high"]).all()
    assert out.raises_risk.map(len).max() <= 3


def test_unknown_category_still_scores(model, feats):
    """A courier or category the model never saw must not crash the API."""
    from src.models.predict import predict_orders
    X = feats[feats.split == "test"].head(3).copy()
    X["courier"] = X["courier"].astype(object); X["category"] = X["category"].astype(object)
    X.loc[X.index[0], "courier"] = "NewCourierCo"
    X.loc[X.index[1], "category"] = "toys"
    assert predict_orders(model, X).risk.between(0, 1).all()


def test_rejects_missing_or_empty_inputs(model, feats):
    from src.models.predict import predict_orders
    X = feats[feats.split == "test"].head(3)
    with pytest.raises(ValueError, match="missing input columns"):
        predict_orders(model, X.drop(columns=["addr_len"]))
    Y = X.copy(); Y["addr_len"] = Y["addr_len"].astype(float); Y.loc[Y.index[0], "addr_len"] = np.nan
    with pytest.raises(ValueError, match="missing values"):
        predict_orders(model, Y)


def test_model_never_reads_post_dispatch_columns(model):
    from src.models.predict import used_columns
    forbidden = yaml.safe_load(open(ROOT / "config" / "features.yaml", encoding="utf-8"))["forbidden_inputs"]
    assert not set(used_columns(model)) & set(forbidden)