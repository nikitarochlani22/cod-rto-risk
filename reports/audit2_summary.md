# Audit #2: the old COD blacklist

Semi-synthetic data. The oracle (true outcomes if COD and if prepaid, for every order) is used only to grade, never by the model or the decision engine. Notebook: `notebooks/07_audit2.ipynb` (B1–B4, C1, D1, E1). Code: `src/audits/audit2.py`.

## The rule being audited

From July 2025 the company stopped offering cash on delivery (COD) for:
- 384 "bad" pincodes, picked because they looked like 72% RTO in April–June 2025;
- every order over Rs 3,000.

Blocked customers could only pay online. 60% of them left without buying; 40% paid online.

## Summary

1. The rule cost about **Rs 1.17 crore over 15 months** (Rs 7.8 lakh a month), almost all of it from the Rs 3,000 cap.
2. The pincode blacklist was roughly **break-even in cash** but turned away **396 genuine customers per 1,000 blocked orders**, and **13.8% of the blacklisted pincodes were actually average or safer**.
3. The rule did **not** leave our model blind. The small gap on expensive orders in the test period is drift.
4. Re-weighting old data (IPW) **made the gap worse**. A 5% random "open door" would have **earned money** and measured the truth.
5. On the same blocked customers, **our engine earns Rs 3.62 lakh more per 1,000 orders** than the old rule and turns away **14 genuine customers instead of 370**.
6. Our own engine would create a similar blind spot on its riskiest orders. A **permanent 5% plain-COD holdout** prevents it for **4.5% of the profit gain**.

## A. What the rule really cost (all blocked orders, July 2025 – September 2026)

Cash with the rule (abandoned = Rs 0; paid online = prepaid outcome) compared with cash if COD had been allowed (true COD outcome), on the same orders.

| Per 1,000 blocked orders | Blacklisted pincodes | Orders over Rs 3,000 | All blocked |
|---|---|---|---|
| Blocked orders | 5,933 | 32,334 | 38,267 |
| True RTO if COD | 34.9% | 28.4% | 29.4% |
| Customers who left | 60.5% | 60.2% | 60.2% |
| Genuine customers lost | 396 | 431 | 426 |
| Cash with the rule | Rs 1,24,437 | Rs 5,00,505 | Rs 4,42,199 |
| Cash if COD allowed | Rs 1,28,256 | Rs 8,62,149 | Rs 7,48,364 |
| Effect of the rule | −Rs 3,820 | −Rs 3,61,643 | −Rs 3,06,165 |
| Total over 15 months | −Rs 22,662 | −Rs 1.17 crore | −Rs 1.17 crore |

Expensive orders earn about Rs 1,300 when delivered and only 28% come back, so COD was very profitable for them. Blocking them threw that profit away.

## A. Were the blacklisted pincodes really bad?

Judged on their true COD risk (generator probability), since about 10 orders per pincode are too few to judge each one on observed returns.

| | Value |
|---|---|
| Blacklisted pincodes with COD demand | 377 (median 10 orders each) |
| Their true COD risk | 34.5% (all other COD orders: 24.5%) |
| At or below average risk ("innocent") | 13.8% |
| Below 30% risk | 28.9% |
| Above 50% risk | 17.5% |
| Share that would look innocent on observed returns | 26.0% (unreliable) |

The pincodes were riskier than average, but far from the 72% they showed when the list was made. Picking the worst-looking pincodes from a few weeks of data mostly picks unlucky ones (the winner's curse).

## B. Is the model blind on blocked orders?

Test-period blocked orders that have a features row (the 39% who paid online; checked to be a fair sample of all blocked orders).

| Group | Orders | Predicted | True if COD | Gap | AUC |
|---|---|---|---|---|---|
| Blacklisted pincodes | 589 | 35.5% | 34.0% | −1.6 pts | 0.705 |
| Orders over Rs 3,000 | 3,591 | 26.1% | 29.2% | +3.1 pts | 0.732 |
| Normal COD orders | 68,776 | 24.5% | 25.1% | +0.6 pts | 0.741 |

Smoothing (pincode → district → tier) kept the model from believing the misleading 72%.

## C. Was the gap caused by the rule? Can IPW fix it?

Same check one period earlier (model trained on the train period, graded on blocked validation orders):

| Validation | Predicted | True | Gap |
|---|---|---|---|
| Blacklisted pincodes (372) | 36.6% | 38.4% | +1.9 pts (within noise) |
| Orders over Rs 3,000 (1,993) | 26.9% | 27.3% | +0.4 pts |
| Normal | 24.3% | 24.2% | −0.1 pts |

In validation the model was right on expensive orders. The test gap appears because expensive orders became riskier in the test months: it is drift, not a blind spot left by the rule. The model still had 5,004 expensive COD orders from before July 2025.

IPW (each training row weighted by 1 / the share of its segment's COD demand that became training data: expensive 0.191, blacklisted 0.285) **raised** the test gap on expensive orders from 3.1 to 3.9 points. It can only up-weight pre-July data and cannot create data for a period the rule never allowed (a positivity violation).

## D. A 5% open door (simulated exploration)

A random share of blocked orders (July 2025 – April 2026) allowed to use COD, with their true outcomes added to training.

| | Orders let through | Cash vs keeping them blocked | Test gap, orders over Rs 3,000 |
|---|---|---|---|
| None | 0 | — | 3.1 pts |
| 5% | 1,256 | +Rs 3,84,507 | 2.9 pts |
| 10% | 2,513 | +Rs 8,17,784 | 2.6 pts |

Exploration earned money, since COD beat blocking for these customers. Its main value is measurement, without any oracle:

| 5% explored orders | Measured RTO | 95% interval | Truth |
|---|---|---|---|
| Blacklisted pincodes (195) | 41.0% | 34.1–47.9% | 35.2% |
| Orders over Rs 3,000 (1,061) | 29.0% | 26.3–31.8% | 28.3% |

Within months, the company would have seen that the blocked customers were nowhere near as risky as believed.

## Old rule vs our engine on the same blocked orders

Test-period blocked orders with features (4,180), graded by the simulator with the same random draws. Engine with the business limits tuned on validation (`config/limits.yaml`).

| Per 1,000 blocked orders | Old rule (prepaid only) | Plain COD | Our engine + limits |
|---|---|---|---|
| Cash | Rs 4,77,923 | Rs 7,44,631 | Rs 8,39,948 |
| Customers lost | 57.9% | 0% | 8.0% |
| Genuine customers lost | 370 | 0 | 14 |
| Returns | 9 | 299 | 180 |

| Cash per 1,000 | Old rule | Plain COD | Our engine |
|---|---|---|---|
| Blacklisted pincodes (589) | Rs 1,02,791 | Rs 1,26,375 | Rs 1,55,087 |
| Orders over Rs 3,000 (3,591) | Rs 5,27,187 | Rs 8,46,038 | Rs 9,52,721 |

Engine's actions on these orders: WhatsApp confirmation 58%, plain COD 27%, Rs 99 advance 8%, UPI discount 7%. Deciding order by order beats blocking whole groups, even inside the blacklisted pincodes.

## E. Does our own engine create a blind spot?

Test period, 68,776 COD orders. The engine rarely ships the riskiest orders with plain COD, and outcomes after WhatsApp or the advance are changed by the action. A model retrained on that data would think risky customers are safer than they are. A random 5% of orders always get plain COD (holdout).

| Per 1,000 COD orders | Cash | Customers lost | Returns |
|---|---|---|---|
| Allow all | Rs 1,03,311 | 0% | 251 |
| Engine + limits | Rs 1,27,469 | 5.2% | 171 |
| Engine + limits + 5% holdout | Rs 1,26,377 | 4.9% | 175 |

Cost of the holdout: Rs 1,092 per 1,000 orders, 4.5% of the engine's gain over allow-all.

| Risk decile | Plain COD seen (with holdout) | Holdout orders | True RTO if COD | Holdout estimate |
|---|---|---|---|---|
| 1 (safest) | 100% | 331 | 6.2% | 6.3% |
| 5 | 69% | 330 | 18.6% | 18.2% |
| 8 | 7.6% | 340 | 32.5% | 30.0% |
| 9 | 4.7% | 317 | 43.4% | 40.7% |
| 10 (riskiest) | 4.9% | 340 | 63.5% | 62.9% |

In deciles 9–10, almost all plain-COD outcomes come from the holdout. It keeps about 330 clean labels per decile over the test period, and its estimates match the truth.

## Recommendations

1. Replace group blocks (pincode lists, value caps) with order-level decisions.
2. Never build a block list from a few weeks of data; use smoothed rates (pincode → district → tier).
3. Keep a permanent **5% random plain-COD holdout**. It keeps training labels honest for every risk level, and it is also the baseline for measuring true savings (see Audit #1).
4. If any segment is ever blocked, keep a small random exploration share so the block can be checked.
5. Monitor calibration by segment (week 8): the expensive-order gap in the test period is drift that only delayed-label monitoring can catch.

## Limitations

- Semi-synthetic data: in the generator, which blocked customers abandoned was random, so the 39% who paid online are a fair sample. In real life, abandonment may depend on risk.
- Customer reactions to WhatsApp, the UPI discount and the advance are simulated, not observed (see the sensitivity analysis in `reports/decision_summary.md`).
- Exploration estimates for small segments are noisy (blacklisted pincodes: about 200 orders per 5%).
