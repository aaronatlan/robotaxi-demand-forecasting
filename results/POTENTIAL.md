# How much can a better demand forecast earn?

> **Correction.** The profits below were computed with car values that had lost their sign on some weekdays. The runs
> were done again for the main policies: the conclusions hold, see `DISPATCH.md`. Forecast errors are not affected.

Before training any model, we measured the most a demand forecast could bring to the fleet.
The answer is: very little. Knowing the true demand level of every zone adds 0.09% to the daily profit.

## Setup

14 validation days (January to April 2026, two per weekday), drawn and committed before any simulation.
Same riders, same cars, same fares and same terminal values for every forecast. Only the forecast given
to the LP changes. 150 cars, about 8,070 requests a day. The test period (May to October 2026) was not
downloaded.

| Forecast | What it knows | Mean profit per day | Requests served |
|:--|:--|--:|--:|
| flat | average day of the last 13 published weeks | $134,520 | 6,117 |
| dow | same, by weekday | $135,493 | 6,162 |
| adaptive | dow, scaled by the last 3 hours of requests | $135,134 | 6,146 |
| ideal | 5% of the trips that really happen (reads the future) | $135,616 | 6,167 |
| exact | every future request, pair by pair (reads the future) | $138,538 | 6,265 |
| dow, no repositioning | | $126,883 | 5,765 |
| ideal, no repositioning | reads the future | $126,494 | 5,758 |

## Paired differences

95% Student intervals on the 14 daily differences, in % of the mean dow profit.

| Comparison | $ per day | % | 95% interval |
|:--|--:|--:|:--|
| ideal - dow | +123 | +0.09 | [-0.48, +0.66] |
| adaptive - dow | -360 | -0.27 | [-0.54, +0.01] |
| dow - flat | +974 | +0.72 | [+0.06, +1.37] |
| exact - dow | +3,045 | +2.25 | [+1.72, +2.78] |
| ideal - dow, both without repositioning | -388 | -0.29 | [-1.15, +0.58] |
| dow - dow without repositioning | +8,611 | +6.36 | [+5.18, +7.53] |

## Decision

The rule was fixed before the runs: go on if ideal earns at least 1% more than dow, and move to 28 days
if the interval contains both 0 and 1%. The gain is 0.09% and the whole interval is below 1%, so the rule
says stop.

## What we see

- Repositioning is worth 6.4%, but simple weekday averages already capture that gain.
- A more accurate forecast did not earn more: adaptive has a lower Poisson deviance than dow on
  validation (2.38 against 3.23) and a slightly lower profit.
- Even exact knowledge of every request adds only 2.25%, and no forecast can reach it.

## The most influential day

On 2026-02-23, the quietest day of the period (1,758 requests), ideal earns $4,173 less than dow and
drives almost twice as many empty km (5,973 against 3,112). It stays in the main result.
Without it, ideal - dow becomes +0.32%, interval [+0.10, +0.53] (computed after seeing the results).
The conclusion is the same: below 1%.

A possible cause, not tested: the terminal values of the LP come from an average weekday of 2025, so they
do not fit a day this quiet.

## Limits

- One setting only: 150 cars, 5% of the market, a 3-hour horizon. About 24% of the requests are lost
  with every realistic forecast; a different fleet size could change the value of a forecast.
- The terminal values are those of an average weekday for every forecast. This may favor dow.
- The LP treats the forecast as certain. ideal is therefore a reference, not a proven upper bound.
