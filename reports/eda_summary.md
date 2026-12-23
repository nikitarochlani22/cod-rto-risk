# EDA summary (week 3)

Data: `orders_logged.parquet` (549,235 orders). EDA uses the **train period, COD orders, known labels only** (190,406 orders, base RTO 24.4%). Validation and test were not studied.

## 1. Data quality
- 12/12 checks pass (no duplicates, no time-travel, valid values, labels consistent).
- Missing values only where expected: 4,890 IN_TRANSIT labels; `rto_reason` empty for delivered orders.
- Generated data is clean by design; real cleaning was shown on the assignment sample (week 1).

## 2. Label delay and time split
- Outcome known after: delivered ≤ 7.4 days, RTO ≤ 15.4 days.
- **Censoring trap:** the last weeks look like 3.8% → 0% RTO because deliveries are confirmed faster than RTOs.
- Gap = 16 days; the last 16 days are excluded. Split saved in `config/split.yaml`:

| Split | Dates | COD orders | COD RTO |
|---|---|---|---|
| train | 2025-04-01 → 2026-01-31 | 190,406 | 0.244 |
| val | 2026-02-17 → 2026-04-30 | 42,439 | 0.242 |
| test | 2026-05-17 → 2026-09-14 | 68,907 | 0.250 |

## 3. Strongest single clues (lift = group RTO ÷ 24.4%)
| Clue | RTO | Lift |
|---|---|---|
| Repeat order within 60 min | 64.4% | 2.64 |
| Very short address / junk word | ~48% | ~1.97 |
| Promised 4+ days | 37–46% | 1.5–1.9 |
| Invalid phone | 38.7% | 1.58 |
| Tier 3 (vs tier 1: 16.4%) | 36.5% | 1.50 |
| Address without a number | 35.0% | 1.43 |
| Multi-size order / guest checkout | 34% / 33% | ~1.4 |
| Night order 1–4 am | 31.9% | 1.30 |
| New account < 30 days, Meta ads, fashion/footwear | 27–29% | 1.1–1.2 |
| No signal: weekday, Hinglish, coupon, number of items | ~24% | ~1.0 |

- "First vs repeat" is misleading: **repeat later = 21.3% (safer)**, **repeat within 60 min = 64.4%**.
- Hinglish alone is not a risk signal (lift 1.06): good for fairness.

## 4. Interactions
- Missing house number hurts most in tier 3: gap +10 / +11 / **+17** points (tier 1 / 2 / 3).
- Clues stack: new account × Meta 32.6% vs old account × direct 18.1%.
- Number of risk flags: 0 → 12.9%, 1 → 19.2%, 2 → 29.3%, 3 → 43.7%, 4 → 63.0%, 5+ → 78.6%.

## 5. Cold start (history known at order time)
| | train | val | test |
|---|---|---|---|
| New customer (no earlier order) | 71.6% | 69.6% | 71.5% |
| No known customer outcome | 84.0% | 82.1% | 83.4% |
| Pincode with < 5 known outcomes | 30.5% | 13.0% | 9.9% |
| District with < 30 known outcomes | 11.7% | 1.0% | 0.6% |

- Customer history helps when it exists: past known RTOs 0 / 1 / 2+ → 23.9% / 34.1% / 50.4%.
- Most orders must be judged on order-level clues; pincode rates need smoothing (pincode → district → tier).

## 6. Selection bias from the July-2025 COD rule (`reports/figures/censoring_jul2025.png`)
- Blacklisted pincodes: COD share 82% → 0%; orders per month 640 → 272 (lost customers are invisible).
- COD orders above ₹3,000: ~1,720 per month → 0; only Apr–Jun 2025 data exists for them.
- RTO seen in blacklisted pincodes: ~63% → ~3% (only prepaid orders remain). Both numbers are distorted.

## 7. Stability (`reports/figures/stability_train_val.png`)
- Monthly COD RTO 23.4–25.2% across train + val; feature mix stable.
- Diwali (Oct 2025) raises volume, not risk.
- Test-period drift is left for week 8.

## Decisions for week 4
1. Train the COD model on **COD orders only**, known labels only.
2. Build all history features on the full timeline using only outcomes known before each order, then filter by split.
3. Key features: time since last order (customer / device / address), address quality (number, length, junk, keyboard mash), tier, promised days, invalid phone, guest checkout, account age, multi-size, night, UTM, category, accounts per device.
4. Pincode and courier×pincode risk with hierarchical smoothing (pincode → district → tier).
5. Drop weekday; keep Hinglish only as an address-style feature, not a risk penalty.
6. Never use `delivery_attempts`, `rto_reason`, or post-dispatch timing as inputs.
7. Treat blacklisted pincodes and orders above ₹3,000 as known blind spots (checked in week 5 and Audit #2).
8. Add accounts-on-device and keyboard-mash features; drop weekday, coupon, discount.
9. Logistic regression: use tier + distance, not promised_days.

## 8. Extra signals, ranking and overlap
- Accounts on the same device: 1 → 24%, 2+ → 54% (lift 2.2, rare).
- Keyboard-mash address: 48.5%. Address changed vs previous order: 29.4% (mild).
- Prepaid RTO 2.5%, but tier 3 3.8% and short address 4.9% → decision layer uses a small prepaid risk estimate, not a flat rate.
- Information Value: medium = tier, order kind, address has number, short address, promised days; weak = junk word, distance, device sharing, account age, category, guest, UTM, past RTOs, multi-size.
- IV under-rates rare strong flags (invalid phone, night, shared device): judge by IV and lift together.
- Overlap: promised_days ~0.74 with tier and distance → drop it for logistic regression; CatBoost can keep it.
- Pincode typos cannot be detected from logged data (city/state come from the typed pincode): a known limitation.