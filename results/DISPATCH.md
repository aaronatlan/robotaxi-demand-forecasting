# Corrected profits, and choosing the car and the rider

14 development days (`val_days.json`), rules in `DISPATCH_RULES.md`. Paired differences, 95% intervals, in % of the
mean profit of `dow` ($135,444 a day).

## The corrected car values do not change the main conclusions

Two small differences that looked clear before are not any more: dow - flat, and LightGBM - scaled average.

| Comparison | $ per day | % | 95% interval |
|:--|--:|--:|:--|
| ideal - dow | +99 | +0.07 | [-0.51, +0.66] |
| LightGBM - dow | -87 | -0.06 | [-0.43, +0.30] |
| exact - dow | +3,118 | +2.30 | [+1.73, +2.87] |
| dow - flat | +861 | +0.64 | [-0.05, +1.32] |
| scaled average - dow | -196 | -0.14 | [-0.47, +0.18] |
| LightGBM - scaled average | +109 | +0.08 | [-0.11, +0.27] |
| dow - dow without repositioning | +8,105 | +5.98 | [+4.95, +7.02] |
| ideal - dow, both without repositioning | -461 | -0.34 | [-1.20, +0.52] |
| dow, corrected - before | -49 | -0.04 | [-0.23, +0.16] |

## Using the values of the LP to assign cars loses money

| Policy | Profit | Served | Refused | Against dow | 95% interval |
|:--|--:|--:|--:|--:|:--|
| nearest car (`dow`) | $135,444 | 6,158 | 0 | | |
| best car (`dow_value`) | $133,138 | 6,070 | 0 | -1.70% | [-2.09, -1.32] |
| best car, may refuse (`dow_select`) | $117,877 | 4,512 | 3,344 | -12.97% | [-16.97, -8.97] |

Both lose on all 14 days, so the confirmation days were not used.

**Why.** We checked the rule against the LP on six states of the fleet: at the start of a slot, both accept nearly
the same share of the requests (within 5 points). The rule follows the LP; the values of the LP are the problem. The
LP moves fractions of cars towards a known average demand, so it believes a waiting car will soon find a better
trip. In these states it values 10 minutes of waiting at about $10 per car, that is $60 an hour, while a car really
earns about $39 an hour. It therefore refuses trips it should take.

## Learned values: better than the LP, no gain over the nearest car

A LightGBM regression predicts what an idle car really earns over the next 1 to 180 minutes, from 28 simulated days
of 2025 (314,045 observations). On 7 held-out days its predictions are calibrated within about 5% for most cars, and it
explains 19% of the variance left by the time of day and the window (`value_model.csv`).

Development days, against `dow`:

| Policy | $ per day | % | 95% interval | Refused |
|:--|--:|--:|:--|--:|
| best car, weight 1 | -1,407 | -1.04 | [-1.29, -0.79] | 0 |
| best car, weight 0.5 | -1,505 | -1.11 | [-1.41, -0.81] | 0 |
| best car, may refuse, weight 1 | -9,498 | -7.01 | [-8.39, -5.63] | 27% |
| best car, may refuse, weight 0.5 | +407 | +0.30 | [-0.27, +0.87] | 6% |

The last one, and only that one, was run on the 14 confirmation days:

| | $ per day | % | 95% interval | Better days |
|:--|--:|--:|:--|--:|
| best car, may refuse, weight 0.5 - dow | +15 | +0.01 | [-0.54, +0.56] | 7 of 14 |

The gain seen on the development days did not hold, and the 2% rule is not met. We stop here, as written before the runs.
Picking another car than the nearest one adds empty driving; refusing 6% of the riders brings nothing in return.
