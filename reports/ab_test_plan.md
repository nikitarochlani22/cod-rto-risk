# A/B test plan: WhatsApp confirmation (A2) vs plain COD

Status: **plan, checked on simulated data** (notebook `notebooks/11_ab_test.ipynb`, code `src/experiments/ab_test.py`, tests `tests/test_ab_test.py`). No real test has been run. The numbers below come from the simulator; in real life they are exactly what the test would measure.

## 1. Why this test first

- WhatsApp confirmation is the action used most often after plain COD (about 24% of orders under the final policy).
- In the sensitivity analysis, how well it works was the assumption that moved the headline most (Rs 9,299 swing per 1,000 orders), and its value (95% confirm, RTO × 0.70 in `config/costs.yaml`) is an industry-based **guess**.
- It is cheap and reversible: one message per order, with no money taken from the customer.

## 2. Hypothesis

For orders where the engine would choose WhatsApp confirmation, sending the confirmation **earns more cash per order** than shipping as plain COD. The extra cash comes from fewer returns, and it outweighs the cost of the customers who never confirm and the Rs 5 message.

What we want to **learn**, beyond yes or no, are the two numbers the engine uses:
- **accept rate**: the share of customers who go ahead (confirm);
- **RTO multiplier**: the RTO rate of confirmed and shipped orders divided by the RTO rate of plain-COD orders.

## 3. Design

| Item | Choice | Why |
|---|---|---|
| Who is in the test | Orders where the live engine picks A2 and that are **not** in the 5% plain-COD holdout | The engine already decided WhatsApp is worth it; we test that decision |
| Unit of randomisation | The **customer** (hash of customer id + a test-specific salt) | A repeat customer always sees the same treatment; no mixing |
| Arms | Control: plain COD (A1). Treatment: WhatsApp confirmation (A2). 50/50 | The simplest comparison that answers the question |
| Primary metric | **Cash profit per eligible order** (a walk-away counts as Rs 0) | Puts the benefit (fewer returns) and the cost (lost customers, message) in one number |
| Secondary metrics | Walk-away rate; RTO per eligible order; RTO rate of shipped orders; reply time | Explain *why* the cash moved |
| Readout for the engine | Accept rate and RTO multiplier, with 95% intervals | These go straight into `config/costs.yaml` |
| Looked at, not decided on | Results by tier (1/2/3) and by traffic source | Too small for their own test; a check for big differences |
| Significance | 5% two-sided; 80% power | Standard |
| Minimum effect worth detecting | **Rs 25 per order** | The simulator's true effect is about Rs 37. Rs 25 keeps the test short enough to be practical |
| Sample size | **2,543 orders per arm** (5,086 in total) | Per-order cash SD ≈ Rs 318 |
| Duration | About **38 days** of orders (134 eligible a day at this shop's volume) **plus 16 days** for the outcomes to arrive ≈ 7.7 weeks | |

Sample size for other choices (same SD):

| Detect a difference of | Orders per arm | Days of orders | Weeks incl. label wait |
|---|---|---|---|
| Rs 36.8 (the true effect) | 1,173 | 18 | 4.8 |
| **Rs 25 (planned)** | **2,543** | **38** | **7.7** |
| Rs 18.4 (half the true effect) | 4,692 | 70 | 12.3 |
| Rs 10 | 15,894 | 237 | 36.2 |

Measuring the RTO change alone (29.5% → 19.7% of shipped) needs only ~306 orders per arm. Cash per order is the noisiest metric, so it sets the size.

## 4. Guardrails (checked weekly; stop early only for these)

- **Walk-aways in the treatment arm above 15%** (expected about 8%): the message is driving customers away. Stop and review the message text.
- **Complaints or opt-outs** above the normal level for WhatsApp messages.
- **Tier-3 walk-aways** in the treatment arm above 12%: a fairness check in line with the per-tier limits.
- **No peeking at the primary metric** before the planned sample is complete. One optional interim look at half the sample may stop the test only if p < 0.001 (Haybittle–Peto), which keeps the final 5% test honest.

## 5. Analysis

1. Use only orders whose outcome is known, at least 16 days after the order.
2. Compute the difference in cash per order (treatment − control) with a 95% interval (Welch). Compute differences in walk-aways and RTO rates, each with its own interval.
3. Compute the accept rate and RTO multiplier, with bootstrap intervals (1,000 resamples).
4. **A/A check** before the readout: before the real test, run both arms as plain COD for a week. The difference should be about zero, which proves the assignment and logging work.

## 6. Checked on simulated data (notebook 11)

- **Eligible orders:** 16,215 of 68,776 test COD orders (23.6%), 134 a day, 15,818 customers. Their RTO rate under plain COD is 29.5%.
- **Truth in the simulator:**
  - accept rate 0.922 (the engine assumes 0.95);
  - RTO multiplier 0.669 (the engine assumes 0.70);
  - walk-aways +7.8 points;
  - cash +Rs 36.8 per eligible order.
- **One mock test** at the planned size (2,473 control, 2,613 treatment orders):
  - cash +Rs 41.3 per order (95% CI 23.9 to 58.7);
  - accept rate 0.922 (0.912–0.932);
  - RTO multiplier 0.644 (0.585–0.718);
  - walk-aways +7.8 points;
  - RTO of shipped orders 29.8% → 19.2%.
  - By tier, cash per order rises in every tier (tier 1 Rs 213 → 234, tier 2 201 → 252, tier 3 129 → 177), and walk-aways are 6.9–8.3% in every tier, below the 12% tier-3 guardrail.
- **200 mock tests**, each with fresh samples, arms and customer reactions:
  - average estimate Rs 37.5 vs truth Rs 36.8, so **no meaningful bias**;
  - the 95% interval caught the truth 95% of the time;
  - it found the effect in 98% of tests (power);
  - accept rate 0.923 vs 0.922 (interval caught it 95%, width 0.020);
  - RTO multiplier 0.668 vs 0.669 (interval caught it 98%, width 0.132).
- **200 A/A tests:** 4.0% "significant" (it should be about 5%), average difference Rs +0.1, so false positives are under control.
- **If WhatsApp works worse than assumed:**

| True WhatsApp effect | True Rs per order | Estimated | True multiplier | Estimated | Tests showing it is worse than the engine assumes (CI above 0.70) | Tests showing it loses money | Tests showing it earns money |
|---|---|---|---|---|---|---|---|
| As assumed (× 1) | +36.8 | +36.3 | 0.669 | 0.673 | 0.5% | 0% | 98.5% |
| Half (× 0.5) | +15.8 | +15.4 | 0.827 | 0.831 | **95.5%** | 0% | 42% |
| None (× 0) | −8.9 | −9.2 | 0.997 | 1.001 | **100%** | 17.5% | 0% |

If WhatsApp works only half as well, the test says so 95.5% of the time; if it does not work at all, every time, and it never wrongly claims a money gain.

- **What the mock result would change** in `config/costs.yaml`: accept_rate 0.95 → 0.92 (CI 0.91–0.93); rto_multiplier 0.70 → 0.64 (CI 0.58–0.72).

## 7. What happens after the test

| Result | Action |
|---|---|
| Effect as assumed or better | Keep A2. Put the measured accept rate and multiplier into `config/costs.yaml`. Narrow the sensitivity range |
| Effect weaker but positive | Update `costs.yaml`. Re-tune the walk-away prices on validation (notebook 08, F3). The engine will use A2 on fewer orders. Re-run the sensitivity (notebook 09, S5) |
| No effect or negative | Drop A2 from the action list and re-tune. Then test the Rs 99 advance (A4) next |
| Big difference by tier | Allow a separate A2 effect per tier in `costs.yaml` (needs a bigger follow-up test) |

In every case, keep the **5% plain-COD holdout** running, so the effect can be re-measured later and drift monitoring always has plain-COD orders to check.

## 8. Limitations

- The simulator's reactions are **our assumptions** (`config/simulator.yaml`). The mock test shows the *analysis* works, not what real customers would do.
- The test measures the effect only on orders the engine already sends to WhatsApp. That is the decision we care about, but it says little about using WhatsApp on low-risk orders.
- Customers may learn over time (for example, ignoring messages). A one-off test will not show this; repeat it every 6–12 months, or measure it continuously through a small permanent control group.
