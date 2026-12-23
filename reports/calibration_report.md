# Calibration report

Generated data checked against targets from the assignment sample and industry figures.

| Check | Value | Target | Result |
|---|---|---|---|
| cod_rto | 0.243 | 0.2 - 0.3 | PASS |
| prepaid_rto | 0.025 | 0.015 - 0.035 | PASS |
| cod_share | 0.6 | 0.58 - 0.67 | PASS |
| tier3_vs_tier1 | 2.257 | 1.5 - 3.0 | PASS |
| junk_vs_complete | 2.488 | 2.0 - 3.0 | PASS |
| meta_vs_direct | 1.436 | 1.2 - 1.6 | PASS |
| complete_address_share | 0.691 | 0.67 - 0.76 | PASS |
| junk_address_share | 0.082 | 0.05 - 0.11 | PASS |
| meta_share | 0.382 | 0.34 - 0.42 | PASS |
| one_time_customer_share | 0.711 | 0.6 - 0.8 | PASS |
| oracle_auc | 0.782 | 0.7 - 0.85 | PASS |

## Signal check (gate 1)

Logistic regression on visible columns only, trained on earlier months, tested on later months.

- train rows: 221,605 | test rows: 93,010
- simple model AUC: **0.679**
- oracle ceiling AUC (same test rows): **0.787**
- result: **PASS** (learnable, but not above the ceiling)
