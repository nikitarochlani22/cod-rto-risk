# Data card: COD RTO Risk Intelligence System

## 1. Datasets
| Dataset | Source | Licence | Role | In repo? |
|---|---|---|---|---|
| Assignment sample (`orders_sample.csv`) | Shared take-home assignment file (D2C haircare brand, Apr–Sep 2026) | Unknown | Calibration targets, cleaning case study, real-style test set | No (private) |
| India Post pincode directory (`pincodes.csv`) | data.gov.in, via GitHub republication (dropdevrahul/pincodes-india) | GODL-India | Geography: district, state, coordinates, tiers | No (large) |
| Flipkart product sample (`products.csv`) | Kaggle, PromptCloud "Flipkart Products" | CC BY-SA 4.0 | Product categories and real prices | No (large) |
| Synthetic orders (week 2) | Own generator | — | Main training data | No (generated) |

## 2. Assignment sample: cleaning log (2,018 → 1,969 orders)
| Step | Rows after | Reason |
|---|---|---|
| Raw file | 2,018 | |
| Removed exact duplicates | 1,988 | 30 identical rows |
| Normalised status; kept DELIVERED/RTO | 1,987 | 6 spellings → 2; 1 IN_TRANSIT has no outcome |
| Removed internal test orders | 1,972 | 15 orders (14 junk addresses, 12 RTO); would inflate junk-address RTO from 59.9% to 62.0% |
| Removed ₹0 orders | 1,969 | 3 real products at ₹0 (likely gifts or errors) |

**Flags added (rows kept):** invalid 9-digit phone (17), pincode/state mismatch (3), repeat order within 48 h (27), history undercount (237), impossible history (4, values blanked).
**Privacy:** names and phones removed; phone replaced by an anonymous hashed `customer_id`.
**Final RTO rate:** 28.1% (all COD).

## 3. What we trust and don't trust in the sample
| Used for calibration | Not used (reason) |
|---|---|
| Address quality (junk 60% vs complete 24% RTO) | Order value: each product appears at 8–11 prices (₹299–₹2,999) |
| City tier (21% / 38% / 52%) | Hour of day: flat (322 orders at 2–5 am vs 369 at 7–10 pm) |
| UTM source, items, new vs returning | Weekday: noisy (22–35%, ~280 orders/day) |
| Past RTO pattern (direction) | Rebuilt history: too little in 6 months |
| | Pincode-level risk: 1,063 pincodes, none with 10+ orders |
| | Repeat-customer addresses: same in only 4.4% of cases |

**Conclusion:** the sample appears at least partly synthetic (random prices, flat hours, changing addresses). It is used only for patterns that look realistic, and as a real-style test set.

**History columns:** the given `customer_prior_rto` predicts strongly (0/1/2 past RTOs → 27%/35%/76%) but contradicts the file for 237 orders, and all 4 impossible rows ended in RTO. It cannot be verified, so: impossible values blanked; history also rebuilt point-in-time (only outcomes ≥15 days old); both versions compared in modelling; the generator uses a reduced past-RTO effect (3–4× instead of 4.5×).

## 4. Pincode reference table (157,126 offices → 19,300 pincodes)
- Removed 12 duplicate rows.
- Blanked 13,552 coordinates outside India and 5,303 more than 1.5° (~150 km) from their district centre; refilled from district medians (2 pincodes still missing).
- One row per pincode using the most common district/state (1,168 pincodes span several districts).
- `urban` = mostly non-branch offices or has a head office. `deliverable` = has a delivery office (2 do not).
- Tiers (assumption): tier 1 = 8 metros (Delhi by state, as its pincodes use area names), tier 2 = ~45 large cities, tier 3 = rest → 726 / 2,725 / 15,849 pincodes.

## 5. Product reference table (20,000 → 15,994 products)
- Top-level categories mapped to 6 groups: fashion, footwear, beauty, accessories, home, electronics; other categories dropped.
- Kept selling price ₹99–₹10,000 (COD-relevant range); removed 2 duplicate product IDs; missing brands set to "Unknown".
- 6,223 repeated names are colour/size variants (kept). 198 items show >80% discount (likely inflated MRP); only the selling price is used.
- Median price: beauty ₹355, accessories ₹420, fashion ₹499, electronics ₹599, home ₹600, footwear ₹899.

## 6. Documented assumptions (not measured)
- Night orders (1–4 am): 1.25× RTO risk.
- Festive season (Oct–Nov): RTO spike, size set by assumption.
- Tier mix in the generator may differ from the sample (the sample is one metro-heavy brand).
- All rupee costs and customer acceptance rates in `config/costs.yaml`, each with a sensitivity range.

## 7. Known limitations
- The sample is small (1,969 orders) and partly synthetic; its effects are starting points, tuned in week 2.
- Tier lists are a simplification of real city classifications.
- No public dataset of real Indian COD orders with RTO outcomes exists; the main data is semi-synthetic.

## Generated dataset (week 2, retuned 23 Dec 2026)

Built by `python -m src.generator.run` (seed 20261222, ~25 s). Same seed → identical data.

| File | Rows | Purpose |
|---|---|---|
| `data/generated/orders_logged.parquet` | 548,779 | What the company's database contains. All modelling uses this file. |
| `data/generated/orders_oracle.parquet` | 571,827 | Every order, including abandoned ones, with hidden truth. Grading and audits only. |
| `data/generated/blacklist.parquet` | 384 | Pincodes blocked by the past COD rule. |

Column roles: see `reports/generated_columns.md`. Calibration results: see `reports/calibration_report.md`.

### How it is built
1. **Customers (400,000):** home pincode by tier (45/35/20%), hidden type (genuine 75%, impulsive 15%, multi-app 7%, prank 3%), account age, shared devices, guest checkout, invalid phones.
2. **Addresses:** complete / no house number / junk, shifted by tier and customer type; Hinglish landmarks; keyboard-mash junk; rare pincode typos.
3. **Orders (571,827):** 18 months (Apr 2025 – Sep 2026), evening peak, festive spikes (Diwali ×2.2), real Flipkart products and prices, COD 64% (higher in tier 3), UTM sources, couriers, nearest of 4 warehouses, duplicate orders, real address changes.
4. **Labels:** logistic formula of documented odds ratios (`config/generator_config.yaml` → `labels`). Fashion/footwear ×2.0. Hidden pincode (SD 0.30), district (SD 0.30) and courier×pincode effects plus noise, so even a perfect model reaches only AUC ≈ 0.79. Both potential outcomes (if COD / if prepaid) are kept in the oracle. RTO known 7–15 days after the order; orders unresolved at the snapshot (30 Sep 2026) are IN_TRANSIT.
5. **Post-dispatch columns:** `delivery_attempts`, `rto_reason`. Realistic but known only after shipping → leakage traps (`delivery_attempts` alone scores AUC 0.87, above the ceiling).
6. **Drift from Jul 2026:** Meta ads risk ×1.3 → ×1.6; Shadowfax tier-3 deliveries ×1.6 worse.
7. **Past COD-blocking policy (from Jul 2025):** worst 10% of pincodes (judged on ≥3 orders) plus orders above ₹3,000 → COD blocked; 40% pay prepaid, 60% abandon. Creates selection bias for Audit #2.

### Gate 1 results
- 14/14 calibration checks pass: COD RTO 24.3%, prepaid 2.5%, tier 3 = 2.1× tier 1, junk = 2.4× complete, Meta share 38%, fashion/footwear 30.7%, city RTO 11.3%–61.3% (cities with ≥ 30 COD orders), oracle AUC 0.79.
- Signal check: a simple logistic regression on visible columns scores AUC 0.691 vs oracle ceiling 0.798 → learnable, not too easy.
- Retune history: first version had fashion/footwear at 28–29% (below the 30–40% target) and no city-spread check. Fixed by raising the category effect (1.3 → 2.0) and adding a hidden district effect.
- Not forced: "2 prior RTOs → ~75%" from the sample. The sample's history columns were unreliable (undercounts, impossible rows); the rebuilt history gave ~50%, which the generator matches (~47%).

### Known effects of the past policy (measured with the oracle)
- Blacklisted pincodes looked like 72% RTO; their true COD RTO is 34.9% (small-sample bad luck).
- Logged data shows 3.3% RTO there (only forced-prepaid orders remain), 10× lower than the truth.
- 15% of blacklisted pincodes have average or lower true risk.
- 23,048 orders abandoned; 0 COD orders above ₹3,000 after the rule.

### Limitations
- All behaviour rules are assumptions calibrated to one small, partly synthetic sample and public industry figures; real platforms will differ.
- Effects are fixed by design, so models can recover them more cleanly than real data allows.
- Pincode typos are simulated but undetectable in logged data (city/state come from the typed pincode).
- No sellers, phones or browsing behaviour are simulated.
- Customer responses to the 5 actions (week 6) are simulated, not observed.
- Addresses are template-based, so address-text modelling is under-tested: a TF-IDF address model added nothing on generated data (validation AUC 0.7354 → 0.7355) but beat a simple rule on the assignment sample (0.605 vs 0.579).