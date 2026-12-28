# Model card: COD RTO risk model (logistic regression)

## What it does
Before a cash-on-delivery (COD) order is shipped, the model estimates the probability that it will come back undelivered (Return to Origin, RTO). Each score comes with up to three plain-language reasons that raise the risk and one that lowers it. The score feeds the decision layer (week 6), which picks one of five actions: allow COD, WhatsApp/IVR confirmation, small UPI discount, ₹99 advance, or prepaid only.

- **Code:** `python -m src.models.train` (fit and save), `src/models/predict.py` (score + reasons), `src/models/reasons.py` (exact reason codes).
- **Saved files (not committed, rebuilt by train.py):** `models/lr_final.joblib`, `models/lr_final_meta.json`.

## Model
- Logistic regression (L2, C = 0.1) in one scikit-learn pipeline, fitted on training data only. The pipeline one-hot encodes category, traffic source and courier; puts splines on distance, order value and account age; and scales everything else.
- 39 inputs, all known before dispatch: order, account, address quality, ordering velocity, customer history, area history (point-in-time, counted only after outcomes mature, i.e. 16 days).
- Chosen over CatBoost and EBM by a rule fixed before seeing results: a challenger must be ≥ 0.01 AUC or ≥ 0.005 log-loss better. Neither was (+0.002–0.003 AUC).

## Data
- **Semi-synthetic** Indian e-commerce orders, Apr 2025 – Sep 2026. Real pincodes and Flipkart prices; customer behaviour comes from a generator calibrated to a real assignment sample and industry figures. See `DATA_CARD.md`.
- **Trained on** 232,612 COD orders with known outcomes (Apr 2025 – Apr 2026). **Tested once** on 68,776 later orders (17 May – 14 Sep 2026), 16-day gaps between periods.
- Outcomes only exist for orders that were allowed COD. Orders blocked by the old policy (384 pincodes, orders over ₹3,000) have no COD outcomes. See limitations.

## Performance (untouched test period)
| Model | AUC | PR-AUC | Lift | Log-loss | ECE | Share of ceiling* |
|---|---|---|---|---|---|---|
| Allow all / legacy rule | 0.500 | 0.251 | 1.0× | 0.564 | 0.010 | 0% |
| Risk-flag count (best rule) | 0.660 | 0.378 | 1.5× | 0.528 | 0.009 | 54% |
| CORDON-style (public recipe) | 0.652 | 0.372 | 1.5× | 0.536 | 0.011 | 51% |
| **This model** | **0.741** | **0.515** | **2.1×** | **0.489** | **0.009** | **81%** |
| CatBoost (challenger) | 0.744 | 0.527 | 2.1× | 0.486 | 0.009 | 82% |
| EBM (challenger) | 0.744 | 0.526 | 2.1× | 0.486 | 0.011 | 82% |

*Share of the improvement achievable by an oracle that knows each order's true risk (AUC 0.799); the rest is chance no data can see.

- **Stable:** walk-forward over 4 periods, AUC 0.732 ± 0.004.
- **Calibrated without a correction step:** ECE 0.007 in walk-forward; Platt and isotonic did not help.
- **Small data:** better than CatBoost below ~20–30K training orders.
- **Cold start:** without any customer or area history, AUC drops only 0.011.

## Fairness
| Segment | Actual RTO | Predicted | AUC |
|---|---|---|---|
| Tier 1 | 17.2% | 17.6% | 0.715 |
| Tier 2 | 24.3% | 23.9% | 0.705 |
| Tier 3 | 35.3% | 34.8% | 0.705 |
| First-time buyers | 23.6% | 22.9% | 0.718 |
| Returning buyers | 25.7% | 26.6% | 0.757 |

Predictions are within ~1 point of reality for every tier, so small-town customers are not given inflated risk. Equalized odds (who gets blocked among genuine customers) is checked in week 7.

## Explanations
- Reason codes are **exact** for this model: baseline + per-feature contributions = the score (error ~1e-14). They are grouped into 12 readable reasons (address quality, account, rapid repeat orders, shared device, delivery area, …).
- They match hidden customer behaviour the model never saw (prank → address/account/shared device; multi-app → rapid repeats), and CatBoost's SHAP ranks the reasons the same way (Spearman 0.99).

## Limitations and risks
1. **Synthetic data.** Behaviour rules are assumptions. Real performance must be re-measured on real orders.
2. **Selection bias.** No outcomes exist for orders the old policy blocked, so the model is unverified there (measured with the oracle in Audit #2, week 7).
3. **Drift.** After the July 2026 change, ranking held (AUC 0.742 → 0.741), but Shadowfax tier-3 orders were under-predicted by ~9 points and Meta ads by ~3. Input-drift monitors do not see this; only outcome monitoring by segment does, about 26 days later. Plain retraining does not fix it; a segment correction does (week 8).
4. **Label delay.** Outcomes take up to 16 days, so problems are always found late.
5. **Impulsive buyers** (who change their minds) are hard to spot from order data.
6. **Not for:** prepaid orders, return-after-delivery prediction, or any use with post-dispatch data (delivery attempts, RTO reason) as inputs.

## Intended use
A decision-support score for choosing a COD action. Not to be used alone to refuse service: the decision layer weighs the cost of losing a genuine customer, and fairness limits (e.g. tier-3 block rate) apply.

## Fairness (week 7)

Checked on the test period with the simulator (details: `reports/fairness_summary.md`).

- Harsh actions are not biased: honest tier-3 customers get the Rs 99 advance or prepaid-only 0.2% of the time (tier 1: 1.9%).
- Mild actions are not equal: very safe small-town customers (true risk under 10%) get a WhatsApp or UPI prompt 22% of the time vs 5% in tier-1 cities, because the model leans on area return rates. Removing the tier feature does not change this (pincode and district rates carry the same signal).
- With different true return rates by tier (17% vs 38%), calibration and equalized odds cannot both hold. The model is calibrated by tier (predicted 17.7 / 24.3 / 35.5% vs actual 17.3 / 25.0 / 37.6%); the decision layer limits harm with a walk-away limit in every tier (prices Rs 150 / 213 / 219, tuned on validation), keeping customers lost at 3.6 / 5.3 / 5.1% for Rs 1,442 per 1,000 orders.
- First-time and returning customers are treated alike (honest customers given an action: 39% vs 40%).

## Use in production

`src/decision/pipeline.py` refuses missing columns, blank values and impossible tiers, clips numbers to the training range, scores unseen categories, and sends a stable 5% of orders (hash of the order id) to plain COD as a holdout. Since July 2026 the model under-predicts by about 1–2 points (drift): monitor calibration by segment and recalibrate.
