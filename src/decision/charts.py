"""Step 8 helpers: the cost matrix (Rs per outcome for each action) and the profit-vs-strictness curve."""
import numpy as np
import pandas as pd

from src.decision.economics import order_economics
from src.decision.limits import decide_with_limits
from src.decision.simulator import simulate, summarise

OUTCOMES = ["delivered", "returned (RTO)", "customer walks away"]


def cost_matrix(order_value, category, costs):
    """Cash (Rs) the company makes for ONE order under each action and outcome (same rules as the simulator).
    A3 is shown for a customer who switches to UPI (one who stays on COD is the same as A1)."""
    e = order_economics(pd.DataFrame({"order_value": [order_value], "category": [category]}), costs).iloc[0]
    a = costs["actions"]
    fee = e.upi_fee_rate * order_value
    cod_ok, cod_rto = e.margin_profit - e.cod_fee, -e.rto_loss
    pre_ok, pre_rto = e.margin_profit - fee, -(e.rto_loss + fee)
    msg, disc = a["A2_confirmation"]["extra_cost"], a["A3_upi_discount"]["discount"]
    adv, adv_fee = a["A4_partial_advance"]["advance"], a["A4_partial_advance"]["upi_fee_rate"] * a["A4_partial_advance"]["advance"]
    rows = {
        "A1 allow COD":               [cod_ok, cod_rto, np.nan],
        "A2 WhatsApp confirmation":   [cod_ok - msg, cod_rto - msg, -msg],
        "A3 UPI discount (switches)": [pre_ok - disc, pre_rto, 0.0],
        "A4 Rs 99 advance":           [cod_ok - adv_fee, cod_rto + adv - adv_fee, 0.0],
        "A5 prepaid only":            [pre_ok, pre_rto, 0.0],
    }
    return pd.DataFrame(rows, index=OUTCOMES).T


def strictness_curve(p_cod, p_prepaid, eco, costs, tier, truth, reactions, u, lam_tier3=0.0,
                     prices=(1500, 600, 300, 150, 80, 0, -80, -150, -300, -600)):
    """Sweep the price per expected lost customer from very high (lenient: almost everyone gets COD) to
    negative (strict: the engine prefers pushing customers away). Each point = one policy, graded by the simulator."""
    rows = []
    for la in prices:
        acts = decide_with_limits(p_cod, p_prepaid, eco, costs, tier, la, lam_tier3)
        s = summarise(simulate(acts, eco, truth, costs, reactions, u), costs, tier)
        rows.append({"price per lost customer": la, "strict share": acts.isin(["A4_partial_advance", "A5_prepaid_only"]).mean(),
                     "non-COD share": (acts != "A1_allow_cod").mean(), **s})
    return pd.DataFrame(rows)