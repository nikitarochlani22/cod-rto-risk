# Week 6: decision layer summary

**Bottom line.** On the untouched test period (17 May – 14 Sep 2026, 68,776 COD orders), the logistic regression risk score plus the 5-action decision engine, run under two business limits (at most 5% of customers lost, at most 15% of tier-3 orders given a strict action), earns **Rs 24,144 more cash per 1,000 COD orders than allowing all COD (+23%)** and Rs 10,499 more than a CORDON-style threshold rule. It cuts returns from 251 to 171 per 1,000 orders and turns away 13 genuine customers per 1,000. The result holds in all 25 sensitivity scenarios.

All amounts are cash per 1,000 test COD orders, graded by the simulator. The data is semi-synthetic: amounts are estimates under the assumptions in `config/costs.yaml` and `config/simulator.yaml`, not figures from a real company.

## 1. How decisions are made and graded

| Part | File | What it knows |
|---|---|---|
| Money per order | `src/decision/economics.py` | Order value, category, `config/costs.yaml` |
| Prepaid risk | `src/decision/prepaid.py` | Logistic regression on logged prepaid orders (predicted 2.55% vs actual 2.46%) |
| Decision engine | `src/decision/engine.py` | Model risk, prepaid risk, money per order, **average** customer reactions. Never the oracle (tested) |
| Business limits | `src/decision/limits.py` | Two penalty prices, tuned on validation, applied once to test |
| Simulator (grading only) | `src/decision/simulator.py` | Each customer's hidden type, reactions per type, true outcome under COD and prepaid |
| Reason sentence | `src/decision/explain.py` | Model reason codes + money; explains the action, never changes it |

Money for a typical order: a delivered order earns Rs 250 on average and a returned one loses Rs 228, so COD stops paying above about 43% risk. 12% of COD orders lose money even when delivered (too cheap to cover shipping and the COD fee).

## 2. Policy comparison (test)

| Policy | Cash per 1,000 | Gain vs allow all | Customers lost | Returns per 1,000 | Tier-3 strict |
|---|---|---|---|---|---|
| Allow all COD | Rs 1,03,311 | — | 0% | 251 | 0% |
| CORDON-style thresholds (0.29 / 0.47) | Rs 1,16,955 | +Rs 13,644 | 3.1% | 204 | 0.6% |
| Risk-flag count + engine | Rs 1,38,687 | +Rs 35,376 | 12.8% | 117 | 57.5% |
| Logistic regression + engine, no limits | Rs 1,42,513 | +Rs 39,202 | 12.4% | 112 | 60.5% |
| **Logistic regression + engine + limits (recommended)** | **Rs 1,27,455** | **+Rs 24,144** | **5.2%** | **171** | **0.7%** |
| Oracle risk + engine (ceiling, no limits) | Rs 1,45,518 | +Rs 42,207 | 12.8% | 105 | 57.7% |

- Without limits the engine captures 93% of the best possible gain, but loses 12.4% of customers and gives 60.5% of tier-3 orders a strict action.
- The limits cost Rs 15,058 (−11%) and cut genuine customers turned away from 44 to 13 per 1,000.
- Action mix with limits: allow COD 52.3%, WhatsApp confirmation 28.0%, UPI discount 15.0%, Rs 99 advance 4.7%.
- By tier with limits: customers lost 3.6% / 6.6% / 5.7%, strict actions 4.0% / 8.2% / 0.7% (tier 1 / 2 / 3).
- Validation trade-off (most cash for each limit on customers lost): 3% Rs 1,24,429; 5% Rs 1,29,466; 8% Rs 1,35,852; 10% Rs 1,39,055.

## 3. Model choice confirmed in rupees

Pre-registered rule: switch from logistic regression only if a challenger earns at least 2% more and the 95% confidence interval stays above zero.

| Challenger (vs logistic regression) | No limits | With limits | Tier-3 strict with limits | Switch? |
|---|---|---|---|---|
| CatBoost | +Rs 134 (CI −178 to +469) | +Rs 331 (CI −203 to +841) | 11.7% | No |
| XGBoost | −Rs 48 (CI −384 to +286) | +Rs 184 (CI −353 to +695) | 11.3% | No |
| EBM | −Rs 154 | — | — | No |

Both boosting models give about 11% of tier-3 orders a strict action against 0.7% for logistic regression, for no reliable extra profit. A simple flag-count score with the same engine reaches Rs 21,185 under limits, so the engine produces about 88% of the gain and the model the rest.

## 4. Where the gain comes from

Of 251 orders per 1,000 that would come back under plain COD, 171 still do. The 80 avoided returns split evenly: 40 would-be refusers walked away before shipping, and 40 went ahead and were delivered or paid online. The cost is 12 genuine customers lost per 1,000.

| Action | Orders per 1,000 | Would return under COD | Still returned | Bad orders stopped per genuine customer lost | Gain |
|---|---|---|---|---|---|
| Allow COD | 523 | 69 | 69 | — | Rs 0 |
| WhatsApp confirmation | 280 | 80 | 49 | 3.9 | +Rs 9,537 |
| UPI discount | 150 | 72 | 47 | 1.4 (works by moving orders to online payment) | +Rs 7,222 |
| Rs 99 advance | 47 | 30 | 5.5 | 4.5 | +Rs 7,385 |

Cost matrix for a Rs 1,000 fashion order: delivered +Rs 200 (COD) to +Rs 210 (prepaid); returned −Rs 234 under COD, −Rs 137 with the Rs 99 advance. On the profit-vs-strictness curve, pure cash peaks at Rs 1,43,455 when 26% of customers are pushed away, which is why the limits exist.

## 5. Robustness

- **Sensitivity (policy frozen, 25 scenarios):** gain over allowing all COD stays between Rs 18,174 and Rs 29,401, and over CORDON-style between Rs 7,175 and Rs 13,944. It wins every scenario.
- **Most influential assumptions:** WhatsApp filtering effect (swing Rs 10,547), damage on returns (7,309), WhatsApp reply rate (7,194), UPI switch rate (6,769), margin (6,205). The COD fee matters least (502).
- **Everything weaker at once:** with all action effects halved the gain is Rs 13,942; with no effect at all it is still Rs 1,405. Worst tested corner: Rs 42,520 vs Rs 34,853 (allow all) and Rs 38,590 (CORDON-style).
- **Lost-customer cost:** with the limits re-tuned, Rs 0 / 100 / 300 give gains of Rs 24,481 / 24,127 / 24,325, so the Rs 100 assumption does not drive the result.
- **Random draws:** across 10 simulator seeds the gain over allowing all COD varies by about ±Rs 380.
- **Engine vs reality:** the engine's own cash estimate is about 3% too optimistic. The model risk is slightly low after the July 2026 drift, and the Rs 99 advance loses about 45% of the risky customers it is shown to, against the 25% average the engine assumes.

## 6. Audit #1: the common savings formula

| Policy | "RTOs caught" | Share "caught" | Claimed (caught × average RTO cost) | True gain | Overstated by | Truly avoided |
|---|---|---|---|---|---|---|
| CORDON-style | 115 | 45.6% | Rs 26,074 | Rs 13,644 | +91% | 18.6% |
| Ours, no limits | 220 | 87.7% | Rs 50,070 | Rs 39,202 | +28% | 55.3% |
| **Ours + limits** | **182** | **72.5%** | **Rs 41,405** | **Rs 24,144** | **+71%** | **32.0%** |

The formula assumes every flagged return is prevented and that actions are free. Only 80 of the 182 flagged returns are avoided. A variant that assumes every flagged order is blocked says all three policies lose money, which is wrong in the other direction.

True gain of the recommended policy, by outcome:

| Outcome | Orders per 1,000 | Rs per 1,000 |
|---|---|---|
| Returns avoided | 80.0 | +28,759 |
| Flagged returns that still came back | 101.9 | +268 |
| Genuine customers who walked away | 12.0 | −3,131 |
| Genuine customers who went ahead (messages, discounts, fees) | 283.0 | −1,752 |
| Not flagged (plain COD) | 523.1 | 0 |
| **Total** | 1,000 | **+24,144** |

**Recommended measurement:** report the incremental gain against plain COD on the same orders. In production, estimate it with a small random holdout kept on plain COD: savings = returns actually prevented × their value − lost genuine sales − action costs, with the prevention and walk-away rates measured rather than assumed to be 100% and 0%.

## 7. Recommendations

1. Deploy logistic regression + engine + limits. Tune the abandonment limit to about 4.5% to leave a margin (the 5% target landed at 5.2% on test).
2. Run the WhatsApp confirmation A/B test first: it is the assumption that moves profit the most (week 8 plan).
3. Keep a small plain-COD holdout to measure savings correctly and to keep learning.
4. Monitor abandonment and calibration by segment weekly; reactions can shift abandonment (10% fewer WhatsApp replies pushed it to 7.8%).
5. Consider a minimum order value for COD: 12% of COD orders lose money even when delivered.

## 8. Assumptions and limitations

- Money values and average reactions come from `config/costs.yaml`; reactions per hidden customer type come from `config/simulator.yaml`. Both are assumptions, tested in section 5.
- The Rs 100 lost-customer cost was chosen after looking at test outputs; it is reported as an assumption, and the limits make the result insensitive to it.
- The simulator knows the true outcome under every action, which only a synthetic dataset can provide. A real company would estimate these effects with A/B tests and a holdout.
- Orders blocked by the old blacklist have no COD data and are not in this comparison; they are covered by Audit #2 (week 7).
- Tier-3 customers are lost slightly more often than tier-1 (5.7% vs 3.6%); equalised outcomes for genuine customers are checked in week 7.

Figures: `reports/figures/limits_tradeoff.png`, `sensitivity_tornado.png`, `cost_matrix.png`, `profit_vs_strictness.png`, `action_breakdown.png`, `audit1_claimed_vs_true.png`.
