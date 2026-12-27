# Test results, May to October 2026

Rules written before opening the period: `TEST_RULES.md`, tag `frozen-before-test`. The model, the code and the days
did not change since. Everything that was run on these months is reported here.

**The model predicts demand better than every baseline on six months it had never seen. The fleet earns the same.**

## Main measure: profit

28 days, paired differences (`test_profit.csv`).

| | Weekday average | LightGBM | Difference | 95% interval |
|:--|--:|--:|--:|:--|
| Profit per day | $142,788 | $142,866 | +$78 (+0.05%) | [-$125, +$280], or [-0.09%, +0.20%] |
| Trips served | 6,373 | 6,380 | +7.3 | [-0.7, +15.3] |
| Empty km | 6,330 | 6,387 | +57 | [-18, +132] |

LightGBM is ahead on 18 days of 28. Without the most influential day (October 14, -$1,346), the difference is
+$130 (+0.09%). The interval contains zero and leaves out any gain above 0.2%.

## Forecast error

Mean Poisson deviance over 183 days, one decision per hour, lower is better (`test_forecast.csv`).

| Month | LightGBM | Scaled by the last 3 hours | Weekday average | Single average |
|:--|--:|--:|--:|--:|
| May | 1.88 | 2.10 | 2.47 | 5.22 |
| June | 2.01 | 2.32 | 2.87 | 4.88 |
| July | 2.13 | 2.69 | 3.09 | 5.27 |
| August | 1.76 | 2.09 | 2.69 | 5.21 |
| September | 1.96 | 2.32 | 2.90 | 5.50 |
| October | 1.65 | 1.69 | 2.55 | 5.78 |
| **All** | **1.90** | **2.20** | **2.76** | **5.31** |

- Against the scaled average: -0.31 (standard error 0.04), better on 149 days of 183. Without the most influential
  day (September 7, Labor Day): -0.28 (0.03).
- Against the weekday average: -0.86 (0.09), better on 179 days. Without July 4: -0.82 (0.08).
- The model is ahead in all six months, by little in October.

## Checks

- Fingerprints verified before each step. On 7 test days, replacing everything after the decision time with wrong
  values does not move the forecast.
- 184 days downloaded, no empty slot, operator's share between 4.98% and 5.02% each month, no missing weather value.
- **Gap found after opening:** the city's file of past event permits stops in August 2026, so the model saw no event
  in September and October. Nothing was changed, as the rules require. In validation this group of inputs brought
  nothing (`ablation_val.csv`).

The limits listed in `TEST_RULES.md` apply.
