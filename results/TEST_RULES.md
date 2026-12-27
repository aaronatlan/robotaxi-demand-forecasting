# Rules of the test, written before opening it

The test period is May 1 to October 31, 2026. None of its trips, weather or events has been downloaded when this file
is committed. The tag `frozen-before-test` marks this state. `config/frozen.json` holds the fingerprints of the model,
the code, the simulator, its tables and the 28 days; `scripts/open_test_period.py` refuses to run if one of them changed.

## What is measured

1. **Main measure: profit.** Mean paired difference of daily profit between the LightGBM forecast and the weekday
   average (`gbdt - dow`), on the 28 days of `config/test_days.json`: 4 of each weekday, drawn at random, holidays
   and clock changes left out, at most 2 per week. 95% Student interval over days, and the same mean without the most
   influential day.
2. **Forecast error.** Poisson deviance by day, one decision per hour, on every day from May 1 to October 30, holidays
   included. LightGBM against the weekday average and against the weekday average scaled by the last 3 hours.
   The same by month, and without the most influential day. The error of neighbouring days is correlated, so the
   intervals over days are a little too narrow; the results by month show whether the sign is stable.

No other model or policy is run on the test period.

## What we expect

Validation gave -0.06% [-0.43, +0.30] for the profit, so we expect **no gain in profit**, and a lower forecast error
(2.06 against 2.38 and 3.23). With 28 days, a profit difference below about 0.3% cannot be told from zero.

## What we do with the result

It is published as it comes. The model is not trained or tuned again after this. An idea that comes from the test goes
to "Next steps", without a number measured on these months. A crash may be fixed only if the fix does not
change the forecasts or the rules, and it is written in the results.

## Known limits

- The market totals are assumed to be public after 60 days. In 2026 the TLC published some months later than that (the
  file of October came on December 7). Every forecast uses the same rule, so the comparison is fair, but all of them
  are a little optimistic about how recent the totals are.
- Final car values and mean fares come from the whole year 2025. They were all known on May 1, 2026, but not in
  January 2026: the validation profits used them slightly too early, in the same way for every policy.
- The TLC only records completed trips. Requests that nobody served are missing.
- The operator is simulated: it receives a random 5% of the trips.
