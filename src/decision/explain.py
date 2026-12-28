"""One plain sentence per decision: which action, why (the model's top reasons), and the money behind it.

Reasons EXPLAIN the engine's choice; they never change it (an override would cost profit and could
break the business limits). Built from the week 5 reason codes of the saved final model.
"""
import numpy as np
import pandas as pd

from src.models.predict import predict_orders

OPENING = {
    "A1_allow_cod": "Allow COD",
    "A2_confirmation": "Ask for WhatsApp/IVR confirmation",
    "A3_upi_discount": "Offer a UPI discount",
    "A4_partial_advance": "Ask for a Rs 99 advance",
    "A5_prepaid_only": "Prepaid only",
}
WHY_ACTION = {
    "A2_confirmation": "a quick check that filters out orders the customer would not accept",
    "A3_upi_discount": "orders paid online rarely come back",
    "A4_partial_advance": "customers who will refuse the parcel rarely pay upfront, and the Rs 99 is kept if it returns",
    "A5_prepaid_only": "COD is not worth the risk for this order",
}


def _short(reason):
    """'Address quality: no house or flat number in address' -> 'no house or flat number in address'."""
    return reason.split(": ", 1)[1] if ": " in reason else reason


def decision_sentence(action, risk, raises, lowers, cod_loses_when_delivered=False, gain_vs_cod=None, max_reasons=2):
    head = f"{OPENING[action]} (RTO risk {risk:.0%})"
    if action == "A1_allow_cod":
        why = [_short(r) for r in lowers[:1]]
        return f"{head}: low risk" + (f" ({why[0]})" if why else "") + "."
    reasons = [_short(r) for r in raises[:max_reasons]]
    if cod_loses_when_delivered:
        reasons.insert(0, "order value too low for COD to pay even if delivered")
    text = f"{head}: " + ("; ".join(reasons[:max_reasons + 1]) if reasons else "risk above the break-even for this order")
    text += f". Why this action: {WHY_ACTION[action]}"
    if gain_vs_cod is not None and gain_vs_cod > 0:
        text += f" (expected Rs {gain_vs_cod:,.0f} better than plain COD)"
    return text + "."


def explain_decisions(model, orders, actions, eco, expected=None):
    """orders: feature rows (one per order). actions: Series of chosen actions (same index).
    expected: optional decide() output with ep_* columns, for the 'better than COD' amount."""
    rc = predict_orders(model, orders)
    e = eco.loc[orders.index]                              # line the money up by order, not by position
    loses = (e.margin_profit - e.cod_fee < 0).to_numpy()
    gain = None
    if expected is not None:
        ep = expected.loc[orders.index]
        gain = np.array([ep.loc[i, "ep_" + a] - ep.loc[i, "ep_A1_allow_cod"] for i, a in zip(orders.index, actions.loc[orders.index])])
    out = []
    for k, (i, r) in enumerate(rc.iterrows()):
        out.append(decision_sentence(actions.loc[i], r.risk, r.raises_risk, r.lowers_risk, bool(loses[k]),
                                     None if gain is None else gain[k]))
    return pd.Series(out, index=orders.index, name="explanation")