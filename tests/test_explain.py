"""Decision sentences: every action gets a readable sentence with its risk; the money reason appears only when true."""
from src.decision.explain import OPENING, decision_sentence


def test_every_action_has_a_sentence_with_risk():
    for a in OPENING:
        s = decision_sentence(a, 0.42, ["Address quality: no house or flat number in address", "Account: guest checkout (no account)"],
                              ["Delivery area: pincode returns 9% of COD orders"])
        assert s.startswith(OPENING[a]) and "42%" in s and s.endswith(".")


def test_reasons_and_money_reason():
    s = decision_sentence("A4_partial_advance", 0.6, ["Shared device: 7 accounts have used this device"], [], gain_vs_cod=90)
    assert "7 accounts have used this device" in s and "Rs 90 better" in s and "too low" not in s
    cheap = decision_sentence("A2_confirmation", 0.3, [], [], cod_loses_when_delivered=True)
    assert "order value too low" in cheap
    assert decision_sentence("A1_allow_cod", 0.05, [], []) == "Allow COD (RTO risk 5%): low risk."


def test_money_reason_is_matched_to_the_right_order():
    """Regression: on a subset of orders, the 'value too low' reason must follow each order's own value."""
    from pathlib import Path
    import pandas as pd
    import pytest
    root = Path(__file__).resolve().parents[1]
    if not (root / "models" / "lr_final.joblib").exists():
        pytest.skip("run  python -m src.models.train  first")
    from src.decision.economics import load_costs, order_economics
    from src.decision.explain import explain_decisions
    from src.models.predict import load_model
    f = pd.read_parquet(root / "data" / "interim" / "features.parquet")
    v = pd.read_parquet(root / "data" / "generated" / "orders_logged.parquet", columns=["order_id", "order_value"])
    te = f[(f.split == "test") & (f.payment_method == "COD")].head(400).merge(v, on="order_id")
    eco = order_economics(te, load_costs())
    sub = te.iloc[::7]                                                 # a subset with a non-contiguous index
    acts = pd.Series("A2_confirmation", index=te.index)
    ex = explain_decisions(load_model(), sub, acts, eco)
    cheap = (eco.loc[sub.index].margin_profit - eco.loc[sub.index].cod_fee < 0)
    assert (ex.str.contains("order value too low") == cheap).all()