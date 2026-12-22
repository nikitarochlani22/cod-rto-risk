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