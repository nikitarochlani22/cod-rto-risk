"""XGBoost challenger: trains, gives valid probabilities, and survives a category it never saw."""
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
FEATS = ROOT / "data" / "interim" / "features.parquet"


@pytest.mark.skipif(not FEATS.exists(), reason="run notebook 04 first")
def test_xgboost_trains_and_handles_unseen_categories():
    from src.models.xgb import fit_xgboost, predict_xgb
    df = pd.read_parquet(FEATS)
    df = df[(df.payment_method == "COD") & df.is_rto.notna() & (df.split == "train")].sample(6000, random_state=0)
    model = fit_xgboost(df.iloc[:5000], df.iloc[5000:], params={"n_estimators": 50})
    new = df.iloc[:3].copy()
    new["courier"] = new["courier"].astype(object); new.loc[new.index[0], "courier"] = "NewCourierCo"
    p = predict_xgb(model, new)
    assert ((p > 0) & (p < 1)).all()