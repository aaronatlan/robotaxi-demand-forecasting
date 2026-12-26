# Corrected profits, and choosing the car and the rider

14 development days (`val_days.json`), rules in `DISPATCH_RULES.md`. Paired differences, 95% intervals, in % of the
mean profit of `dow` ($135,444 a day).

## The corrected car values do not change the earlier conclusions

| Comparison | $ per day | % | 95% interval |
|:--|--:|--:|:--|
| ideal - dow | +99 | +0.07 | [-0.51, +0.66] |
| LightGBM - dow | -87 | -0.06 | [-0.43, +0.30] |
| exact - dow | +3,118 | +2.30 | [+1.73, +2.87] |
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
