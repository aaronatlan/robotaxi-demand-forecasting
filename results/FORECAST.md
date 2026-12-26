# LightGBM demand model: validation results

> **Correction.** The profits below were computed with car values that had lost their sign on some weekdays. The runs
> were done again for the main policies: the conclusions hold, see `DISPATCH.md`. Forecast errors are not affected.

The model predicts demand better than every baseline, and the fleet earns the same.
These are validation numbers (January to April 2026). The settings were chosen on the same months, so they
are slightly optimistic. The test period (May to October 2026) is still closed.

## Model

LightGBM with a Poisson loss, trained on 2025 (3.0 million rows). The target is the whole market's trips in a
zone and a 10-minute slot, up to 3 hours ahead. It starts from the weekday average scaled by the operator's last
3 hours, and learns the difference. Everything it reads is known at decision time: own requests before the
slot, market totals at least 60 days old, calendar, weather forecast issued the day before, event permits.

## Forecast error

Poisson deviance, mean over 118 days, one decision per hour (lower is better).

| Forecast | Deviance |
|:--|--:|
| weekday average | 3.23 |
| weekday average scaled by the last 3 hours | 2.38 |
| LightGBM | 2.06 |

- Against the weekday average: -1.17 (standard error 0.32), better on 113 days of 118.
- Against the scaled average: -0.31 (0.16), better on 86 days. About half of it comes from January 1.
  Without that day: -0.17 (0.06).

Settings tried: 8 in a grid (`gbdt_val.csv`), then one variant. The first model started from the plain weekday
average and failed on snow days, since trees cannot go below the levels seen in training. Starting from the
scaled average took the deviance from 2.13 to 2.06, a difference of about one standard error.

## What each group of inputs brings

Increase in deviance when the group is removed (`ablation_val.csv`).

| Removed | Increase | Standard error |
|:--|--:|--:|
| recent requests | +0.96 | 0.29 |
| calendar | +0.06 | 0.02 |
| weather forecast | -0.01 | 0.04 |
| event permits | -0.03 | 0.02 |

Weather and events bring nothing measurable. City permits do not list concerts or arena games, so this says
little about large events in general.

## Profit

Same 14 days, riders and cars as in `POTENTIAL.md`. Paired differences, 95% intervals, % of the weekday profit.

| Comparison | $ per day | % | 95% interval |
|:--|--:|--:|:--|
| LightGBM - weekday average | 0 | 0.00 | [-0.28, +0.28] |
| LightGBM - scaled average | +359 | +0.27 | [+0.05, +0.48] |
| ideal - LightGBM | +123 | +0.09 | [-0.31, +0.49] |

LightGBM loses $1,440 on 2026-02-23, the snow day. Without it, the gain over the weekday average is $110 a day.
