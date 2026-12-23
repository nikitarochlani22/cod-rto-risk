# EDA summary (week 3)

Data: `orders_logged.parquet` after the calibration retune (fashion/footwear effect 2.0, district effect added; 14/14 calibration checks pass).
EDA uses the **train period, COD orders, known labels only** (190,253 orders, base RTO 24.5%). Validation and test were not studied.

## 1. Data quality
- 12/12 checks pass (no duplicates, no time-travel, valid values, labels consistent).
- Missing values only where expected: IN_TRANSIT labels; `rto_reason` empty for delivered orders.
- Generated data is clean by design; real cleaning was shown on the assignment sample (week 1).

## 2. Label delay and time split
- Outcome known after: delivered ≤ 7.4 days, RTO ≤ 15.4 days.
- **Censoring trap:** the last weeks look like ~4% → 0% RTO because deliveries are confirmed faster than RTOs; `too_recent` shows 11.9%.
- Gap = 16 days; the last 16 days are excluded. Split saved in `config/split.yaml`:

| Split | Dates | COD orders | COD RTO |
|---|---|---|---|
| train | 2025-04-01 → 2026-01-31 | 190,253 | 0.245 |
| val | 2026-02-17 → 2026-04-30 | 42,359 | 0.242 |
| test | 2026-05-17 → 2026-09-14 | 68,776 | 0.251 |

## 3. Strongest single clues (lift = group RTO ÷ 24.5%)
| Clue | RTO | Lift |
|---|---|---|
| Repeat order within 60 min | 62.4% | 2.55 |
| Accounts on the same device (2+) | ~53.5% | ~2.2 |
| Very short address / junk word / keyboard mash | ~48% | ~1.95 |
| Invalid phone | 39.8% | 1.62 |
| Multi-size order | 37.8% | 1.54 |
| Promised 4+ days | 36–38% | ~1.5 |
| Tier 3 (vs tier 1: 17.3%) | 35.6% | 1.45 |
| Address without a number | 34.2% | 1.40 |
| Guest checkout | 33.3% | 1.36 |
| Fashion / footwear (vs beauty/home ~17.8%) | 30.8% / 31.1% | ~1.26 |
| Night order 1–4 am | 31.4% | 1.28 |
| New account < 30 days, Meta ads | 27–29% | 1.1–1.2 |
| No signal: weekday, Hinglish, coupon, number of items | ~24% | ~1.0 |

- "First vs repeat" is misleading: **repeat later = 21.3% (safer)**, **repeat within 60 min = 62.4%**.
- Hinglish alone is not a risk signal (lift 1.05): good for fairness.

## 4. Interactions
- Missing house number hurts most in tier 3: gap +9.7 / +10.1 / **+15.5** points (tier 1 / 2 / 3).
- Clues stack: new account × Meta 32.7% vs old account × direct 18.1%.
- Number of risk flags: 0 → 12.9%, 1 → 19.5%, 2 → 29.1%, 3 → 44.1%, 4 → 62.5%, 5+ → 78.6%.

## 5. Cold start (history known at order time)
| | train | val | test |
|---|---|---|---|
| New customer (no earlier order) | 71.6% | 69.6% | 71.6% |
| No known customer outcome | 84.0% | 82.2% | 83.4% |
| Pincode with < 5 known outcomes | 30.5% | 13.1% | 10.0% |
| District with < 30 known outcomes | 11.7% | 1.0% | 0.6% |

- Median known outcomes per test order: customer 0, pincode 65, district 2,533.
- Customer history helps when it exists: past known RTOs 0 / 1 / 2+ → 24.0% / 33.8% / 47.4%.
- Most orders must be judged on order-level clues; pincode rates need smoothing (pincode → district → tier).

## 6. Selection bias from the July-2025 COD rule (`reports/figures/censoring_jul2025.png`)
- Blacklisted pincodes: COD share 81.5% → 0%; orders per month 647 → 301 (lost customers are invisible).
- COD orders above ₹3,000: ~1,720 per month → 0; only Apr–Jun 2025 data exists for them.
- RTO seen in blacklisted pincodes: ~60% → ~3% (only prepaid orders remain). Both numbers are distorted.

## 7. Stability (`reports/figures/stability_train_val.png`)
- Monthly COD RTO 23.6–25.0% across train + val (spread 0.014); feature mix stable.
- Diwali (Oct 2025) raises volume (28,532 COD orders), not risk.
- Test-period drift is left for week 8.

## 8. Extra signals, ranking and overlap
- Accounts on the same device: 1 → 24.0%, 2 → 53.1%, 3+ → 54.1% (rare).
- Keyboard-mash address: 47.8%. Address changed vs previous order: 29.2% (mild).
- Prepaid RTO 2.6%, but tier 3 3.9% and short address 4.7% → decision layer uses a small prepaid risk estimate, not a flat rate.
- Information Value: medium = tier (0.146), order kind (0.135), address has number (0.122), short address (0.113), category (0.110); weak = promised days, junk word, distance, new account, multi-size, account age, device sharing, guest, UTM.
- IV under-rates rare strong flags (invalid phone, night, past RTOs, shared device): judge by IV and lift together.
- Overlap: promised_days ~0.74 with tier and distance → drop it for logistic regression; CatBoost can keep it.
- Pincode typos cannot be detected from logged data (city/state come from the typed pincode): a known limitation.

## Decisions for week 4
1. Train the COD model on **COD orders only**, known labels only.
2. Build all history features on the full timeline using only matured earlier orders, then filter by split.
3. Key features: time since last order (customer / device), address quality (number, length, junk, keyboard mash), tier, category, promised days, invalid phone, guest checkout, account age, multi-size, night, UTM, accounts per device.
4. Pincode and courier×pincode risk with hierarchical smoothing (pincode → district → tier).
5. Drop weekday; keep Hinglish only as an address-style feature, not a risk penalty.
6. Never use `delivery_attempts`, `rto_reason`, or post-dispatch timing as inputs.
7. Treat blacklisted pincodes and orders above ₹3,000 as known blind spots (checked in week 5 and Audit #2).
8. Add accounts-on-device and keyboard-mash features; drop weekday, coupon, discount.
9. Logistic regression: use tier + distance, not promised_days.