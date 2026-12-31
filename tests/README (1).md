# COD RTO Risk Intelligence System

**Predicts, before dispatch, how likely each cash-on-delivery (COD) order is to come back unpaid (RTO, return to origin), then picks the most profitable action for that order within business and fairness limits.** Built for Indian e-commerce on semi-synthetic data.

**Live demo:** https://cod-rto-risk-nikita.onrender.com · [API docs](https://cod-rto-risk-nikita.onrender.com/docs) · free hosting, so the first load after a quiet spell can take about a minute

![Live demo: a risky guest order gets the Rs 99 advance](docs/images/decision.png)

## The problem

In India most online orders are COD, and roughly a quarter of COD orders are refused at the door. The seller pays shipping both ways and earns nothing. Most shops either allow COD for everyone or block it with a blunt rule (a pincode blacklist, a cap on order value). Both leave money on the table and turn good customers away.

## What it does

For every COD order at checkout:

1. **Scores the risk.** A calibrated logistic regression on 42 point-in-time features (order, address quality, account, device, area and courier history) gives P(RTO if sent as plain COD) and the top reasons.
2. **Prices five actions** for that specific order:

   | Action | What happens |
   |---|---|
   | A1 | Allow COD |
   | A2 | WhatsApp confirmation |
   | A3 | Rs 40 UPI discount to pay online |
   | A4 | Rs 99 advance |
   | A5 | Prepaid only |

   Each action's expected profit uses the order's own margin, shipping and return costs, and how customers react to it (some walk away).
3. **Picks the best action under limits:**
   - at most about 5% of customers lost in **every** city tier;
   - few strict actions in small towns;
   - a permanent 5% plain-COD holdout, used for measurement.
4. **Explains the decision** in one sentence and logs it.

```mermaid
flowchart LR
  A[Checkout order] --> B[Feature store<br/>point-in-time history]
  B --> C[Risk model<br/>logistic regression]
  C --> D[Decision engine<br/>expected profit of A1-A5]
  D --> E[Business + fairness limits<br/>per-tier walk-away prices]
  E --> F[Action + reason]
  F --> G[Decision log]
  G --> H[Weekly drift monitor<br/>16-day label delay]
```

## Screenshots

| Expected profit of every action | A random-typing address raises the risk |
|---|---|
| ![Action profits](docs/images/actions.png) | ![Junk address](docs/images/junk_address.png) |

**API docs** (`/docs`):

![API docs](docs/images/api_docs.png)

## Results (test period: 68,776 COD orders, 17 May – 14 Sep 2026, used once)

Per 1,000 COD orders, graded by the simulator against the hidden truth:

| Policy | Cash profit | Returns | Customers lost |
|---|---|---|---|
| Allow all COD | Rs 1,03,311 | 251 | 0% |
| Threshold rule (risk cut-offs) | Rs 1,16,907 | about 204 | 3.1% |
| **Final policy (this project)** | **Rs 1,24,927** | **181** | **4.4%** (3.4 / 5.0 / 4.9% by tier) |

- **+Rs 21,615 per 1,000 orders vs allowing all COD** (+21%, 95% CI +20,764 to +22,474); **returns −28%** (251 → 181).
- **+Rs 8,020 per 1,000 vs the threshold rule** (95% CI +7,170 to +8,785).
- **Model:** test AUC 0.741, ECE 0.009, which is 81% of the way from random to the oracle ceiling (0.799).
  - CatBoost, EBM and XGBoost were within +0.003 AUC.
  - They also failed a profit rule fixed *before* any profit results (switch only for ≥ 2% more profit with a CI above zero).
  - So the simpler, explainable model stayed.
- **Robust:** the final policy beats allow-all and the threshold rule in **25 of 25** sensitivity scenarios (gain Rs 16,358 – 26,161). The biggest unknown is how well WhatsApp confirmation works (a Rs 9,299 swing), so that is the first thing to A/B test.

![Profit vs strictness](reports/figures/profit_vs_strictness.png)

## What makes it more than a model

| Part | Finding | Where |
|---|---|---|
| **Leakage-safe features** | History counts an earlier order only once its outcome was known (16-day maturity). Three leakage traps (delivery attempts, an all-time customer rate) are shown to fake AUC 0.87–1.00. An adversarial check found and removed hidden "clock" features | `src/features/`, `tests/test_leakage.py` |
| **Audit #1: "flagged × cost" overstates savings** | The usual formula claims Rs 37.2K per 1,000 orders for this policy; the true gain is Rs 21.6K (**+72%**). It counts 163 returns as "caught", but only 70 were really avoided | `src/decision/audit1.py` |
| **Audit #2: the old blocking rule** | The Rs 3,000 COD cap and pincode blacklist cost about **Rs 1.17 crore** in 15 months. 14% of blacklisted pincodes were safer than average. Re-weighting (IPW) made the blind spot *worse* (3.1 → 3.9 pts); 5% exploration measured the blocked groups within their intervals and earned +Rs 3.8 lakh | `src/audits/audit2.py`, `reports/audit2_summary.md` |
| **Fairness** | Calibration and equal error rates cannot both hold when tiers differ (Kleinberg et al., 2016). So harm is capped instead: ≤ 5% customers lost in every tier, which costs Rs 1,442 per 1,000 | `src/audits/fairness.py`, `reports/fairness_summary.md` |
| **Drift monitoring** | The July drift changed *risk*, not *inputs*, so input checks (PSI) miss it. A weekly outcome check per segment (z-test, 2 weeks in a row) caught Shadowfax tier 3 33 days after it began, with about one false alarm per 9 months. A quick recalibration added Rs 1,385 per 1,000 orders | `src/monitor/`, `reports/monitoring_summary.md` |
| **A/B test plan** | WhatsApp confirmation vs plain COD: 2,543 orders per arm, about 7.7 weeks. On 200 mock tests it was unbiased, with 95% interval coverage, 98% power and 4% false positives (A/A) | `src/experiments/`, `reports/ab_test_plan.md` |
| **Serving** | FastAPI + Docker on Render. The feature store reproduces the training features exactly (2,012 orders × 42 features, 0 mismatches). A slim store fits in 512 MB. 94 tests | `src/serve/`, `Dockerfile`, `tests/` |

![Drift monitor](reports/figures/drift_monitor.png)

## Data: semi-synthetic, and why

Real order-level RTO data is not public. A generator (`src/generator/`) creates 571,827 orders (Apr 2025 – Sep 2026):
- its behaviour rules are calibrated to a small real assignment sample and published industry figures;
- it has hidden customer types (genuine, impulsive, multi-app, prank);
- it includes a realistic old blocking policy and a drift in July 2026.

Because the generator keeps the **true** outcome of every order under every payment method (an "oracle" file), every decision can be graded honestly. The model only ever sees the "logged" data a real shop would have. Details are in [DATA_CARD.md](DATA_CARD.md) and [MODEL_CARD.md](MODEL_CARD.md).

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (Linux/Mac: source .venv/bin/activate)
pip install -r requirements.txt

python -m src.generator.run                         # generate the data (data/generated/, git-ignored)
# notebooks 03-05: EDA, features (saves data/interim/features.parquet), models, final test
python -m src.models.train                          # final model -> models/
python -m src.decision.pipeline                     # prepaid model + input ranges -> models/
python -m src.serve.feature_store                   # feature store for the API
uvicorn src.serve.app:app --reload                  # website + API on http://127.0.0.1:8000
pytest -q                                           # 94 tests

python -m src.serve.make_deploy                     # slim files for deployment -> deploy/models/
docker build -t cod-rto-risk . && docker run -p 8000:8000 cod-rto-risk
```

| Notebooks | What they cover |
|---|---|
| 02–03 | Generator checks, EDA |
| 04 | Features and leakage tests |
| 05 | Models, calibration, walk-forward, reason codes, final test |
| 06 | Decision engine, simulator, limits, sensitivity, Audit #1 |
| 07 | Audit #2 |
| 08 | Fairness |
| 09 | Stress tests and the final policy |
| 10 | Drift monitoring |
| 11 | A/B test plan and mock test |

## Limitations

- **Semi-synthetic data.** Behaviour rules and customer reactions to A2–A5 are assumptions, so results show the *method*, not a measured real-world gain. They are handled with sensitivity analysis and an A/B test plan.
- **The model does not cross-check the address against the pincode.** Location comes only from the pincode; the address text is read only for quality (junk words, random typing, house number).
- **The tier-3 strictness penalty is a flat Rs 100,** so a near-certain prank order in a small town can get the UPI discount instead of the Rs 99 advance.
- **Very cheap orders** (under about Rs 330) lose money as COD even when delivered; no action fixes that.
- **The free demo** uses a slim feature store (customers active in the last 90 days), so older customers are scored as new. It also sleeps when idle.

## Future work

- Make the tier-3 penalty depend on risk (Rs 100 × (1 − risk)); re-tune on validation and report it as v2.
- An address–pincode mismatch feature, and an address text model trained on real addresses.
- A6 "please correct your address" action, and a minimum COD order value.
- Run the WhatsApp A/B test for real, then put the measured effect into `config/costs.yaml`.
- Risk-dependent walk-away rates, and a recent-window courier × tier rate feature to recover from drift faster.

## Credits

- The **threshold-rule benchmark** is a common industry approach: a logistic regression on raw order fields with two risk cut-offs (0.29 and 0.47) that map orders to allow COD, WhatsApp confirmation or prepaid only. It was adapted from an open-source COD risk project (CORDON) and re-run on this project's data with the same split and metrics.
- Kleinberg, Mullainathan & Raghavan (2016), *Inherent Trade-Offs in the Fair Determination of Risk Scores*.

---

Nikita Rochlani · [GitHub](https://github.com/nikitarochlani22) · [LinkedIn](https://www.linkedin.com/in/nikita-rochlani-81b9b5444)
