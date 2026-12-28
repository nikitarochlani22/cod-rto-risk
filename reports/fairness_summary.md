# Fairness and stress tests (week 7)

Semi-synthetic data, test period (17 May – 14 Sep 2026, 68,776 COD orders). Decisions graded by the simulator, using the oracle only to grade. Notebooks: `notebooks/08_fairness.ipynb` (F1–F3), `notebooks/09_stress.ipynb` (S1–S2). Code: `src/audits/fairness.py`, `src/decision/pipeline.py`. Tests: `tests/test_fairness.py`, `tests/test_stress.py`.

## Summary

1. **Harsh actions are not biased.** Honest tier-3 customers get the Rs 99 advance or prepaid-only 0.2% of the time (tier 1: 1.9%).
2. **Mild actions are not equal.** Honest tier-3 customers get a WhatsApp or UPI prompt 68% of the time, vs 23% in tier 1. Even very safe small-town customers (true risk under 10%) get one 22% of the time, vs 5% in big cities: the model leans on area return rates.
3. **Removing the tier feature changes nothing.** Pincode and district return rates carry the same signal (22% either way).
4. Accurate predictions in every group and equal treatment of honest customers cannot both hold when true return rates differ (17% vs 38%; Kleinberg et al., 2016). The policy therefore **limits harm**: a walk-away limit in every tier, tuned on validation.
5. The decision pipeline **refuses broken input with a clear error**, gives sensible decisions for strange but valid orders, and scores one order with a reason in about 130 ms on a laptop.

## Fairness by city tier (engine + one walk-away limit, week 6 policy)

"Honest" = the order would have been delivered under plain COD.

| | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| Orders | 26,720 | 25,049 | 17,007 |
| True RTO if COD | 17.3% | 25.0% | 37.6% |
| Predicted | 17.7% | 24.3% | 35.5% |
| Customers lost | 3.6% | 6.6% | 5.7% |
| Honest: any action (not plain COD) | 23.2% | 42.3% | 68.0% |
| Honest: harsh action (advance / prepaid only) | 1.9% | 3.9% | 0.2% |
| Honest: walked away | 1.1% | 1.9% | 2.1% |
| Returners: given an action | 54% | 71% | 88% |
| Returners: return avoided | 26% | 36% | 32% |

First-time vs returning customers: honest customers given an action 39.2% vs 40.1%, walked away 1.5% vs 1.9%, harsh action 1.7% vs 3.9% (returning customers with past returns). No issue.

## Same true risk, same treatment?

Share of orders given any action, by true risk band (oracle) and tier:

| True risk | Tier 1 | Tier 2 | Tier 3 |
|---|---|---|---|
| 0–10% | 5.2% | 9.1% | 21.7% |
| 10–20% | 28.3% | 36.6% | 51.6% |
| 20–30% | 49.5% | 64.0% | 75.5% |
| 30–45% | 67.7% | 80.0% | 87.6% |
| 45%+ | 88.4% | 93.5% | 96.0% |

For very safe customers the model predicts 10.7% in tier 1 but 16.8% in tier 3: when it cannot see an individual's risk clearly, it leans on the area average. Without the tier and urban features: 5.4% / 8.6% / 21.7% in the safest band, cash Rs 1,27,503 vs Rs 1,27,469. No effect.

## Fix: a walk-away limit in every tier

Before, the 5% limit applied to the average only. Each tier now has its own price per expected lost customer, tuned on validation: tier 1 Rs 150, tier 2 Rs 213, tier 3 Rs 219 (`config/limits.yaml`, `lam_abandon_by_tier`).

| Test | One limit | Limit in every tier |
|---|---|---|
| Customers lost, tier 1 / 2 / 3 | 3.6% / 6.6% / 5.7% | 3.6% / 5.3% / 5.1% |
| Honest given an action, tier 1 / 2 / 3 | 23% / 42% / 68% | 23% / 35% / 60% |
| Honest walked away, tier 1 / 2 / 3 | 1.1% / 1.9% / 2.1% | 1.1% / 1.5% / 1.9% |
| Customers lost, overall | 5.2% | 4.6% |
| Cash per 1,000 orders | Rs 1,27,469 | Rs 1,26,027 |

Cost: Rs 1,442 per 1,000 orders. Tiers 2 and 3 land slightly above 5% in test, as the overall limit did in week 6: prices were tuned on validation.

## Stress tests

`DecisionPipeline` (used by the API) checks the input, clips numbers to the range seen in training, scores, applies the per-tier limits and the tier-3 price, puts a stable 5% of orders (by a hash of the order id) on plain COD, and writes the reason sentence.

One cheap accessories order, changed one way at a time:

| Case | Risk | Action |
|---|---|---|
| Normal order | 8% | Allow COD |
| Unseen courier, category and traffic source | 12% | Allow COD |
| Rs 10 lakh, 10,000 km away (both clipped) | 11% | Allow COD |
| 500 orders in 24 h, 999 accounts on the device | 99% | Rs 99 advance |
| Brand-new customer, new pincode | 12% | Allow COD |
| Junk address | 37% | WhatsApp confirmation |

Refused with a clear message: a missing column (`missing input columns: ['courier']`), a blank value (`blank values in: ['distance_km']`), tier 5.

Speed on a laptop: one order 131 ms median (95th percentile 170 ms), 1,000 orders 4.4 s. Holdout: 5.9% of 1,000 orders (target 5%).

Month by month (test):

| Month | Predicted | Actual | Gap | Orders with a clipped value |
|---|---|---|---|---|
| May 2026 | 24.5% | 23.9% | −0.6 pts | 0.9% |
| Jun | 24.3% | 24.0% | −0.3 | 1.5% |
| Jul | 24.5% | 26.3% | +1.8 | 2.6% |
| Aug | 24.7% | 25.3% | +0.6 | 3.7% |
| Sep | 24.4% | 25.6% | +1.2 | 4.2% |

The July drift shows up as actual returns rising while predictions stay flat (week 8 monitoring). Clipped values are almost all account age: accounts now older than any seen in training. Harmless, and refreshed at retraining. The action mix is stable every month (about 56% plain COD, 25% WhatsApp, 15% UPI, 3.5% advance).

## Limitations

- The simulator's reactions per customer type are assumptions; fairness results depend on them as much as profit does.
- Tier is the only location group checked. Real deployments should also check states and languages.
- Prices were tuned on validation and land slightly above target in test; deployment should aim a little below 5% (recommended 4.5%).
