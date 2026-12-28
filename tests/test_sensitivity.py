"""Sensitivity helpers change only what they say, and never the original assumptions."""
from src.decision.economics import load_costs
from src.decision.sensitivity import action_effect, go_ahead, set_cost, upi_switch
from src.decision.simulator import load_reactions

COSTS, RX = load_costs(), load_reactions()


def test_set_cost_copies():
    c = set_cost(COSTS, ("margin", "gross_margin_rate"), 0.2)
    assert c["margin"]["gross_margin_rate"] == 0.2 and COSTS["margin"]["gross_margin_rate"] == 0.30


def test_action_effect_factor_1_is_unchanged_and_0_removes_filtering():
    assert action_effect(RX, "A2_confirmation", 1.0) == RX
    r0 = action_effect(RX, "A2_confirmation", 0.0)["A2_confirmation"]
    for t, x in r0.items():
        assert x["go_if_rto"] == x["go_if_deliver"] and x["still_rto"] == 1.0
    assert RX["A2_confirmation"]["prank"]["go_if_rto"] == 0.40          # original untouched


def test_go_ahead_and_upi_switch_stay_valid():
    r = go_ahead(RX, "A4_partial_advance", 0.7)["A4_partial_advance"]["genuine"]
    assert r["go_if_deliver"] == 0.85 * 0.7
    for t, x in upi_switch(RX, 1.5)["A3_upi_discount"].items():
        orig = RX["A3_upi_discount"][t]
        assert abs(x["switch"] + x["stay"] - (orig["switch"] + orig["stay"])) < 1e-12