# Choosing the car and the rider: rules written before the runs

**Correction.** The runs in `potential.csv` and `validation_profit.csv` used car values without their sign, which
reversed their order during the day for some weekdays, and a jump of these values at midnight. They are run again.

**Policies**, all with the weekday average as forecast:
- `dow`: nearest idle car within 10 minutes, every rider served if possible (current policy).
- `dow_value`: the car for which the trip is worth most, using the duals of the horizon LP. No rider is refused.
- `dow_select`: same, and a rider is refused when the car is worth more waiting.

**Two steps.** The 14 days of `val_days.json` serve to develop. The 14 days of `val_days_2.json`, drawn before any of
these runs, serve once to confirm.

**Decision**, on the confirmation days: go on with learned values if `dow_select` or `dow_value` earns at least 2% more
than `dow`. If the 95% interval contains both 0 and 2%, add days before concluding. The share of refused riders is
always reported next to the profit.

## Second attempt: learned values

The values of the LP failed (`DISPATCH.md`). They are replaced by values learned from what idle cars really earn over
the next 3 hours, on 28 simulated days of 2025 with the current policy (`config/value_days.json`).

- Policies: `dow_learned` (best car, no refusal) and `dow_learnedselect` (may refuse), each with weight 1 and 0.5.
  The weight 0.5 is there because the model learns the average income of a car, while one more car in a zone also
  takes riders from the others.
- The best of the four on the 14 development days, and only that one, goes to the 14 confirmation days.
- Same decision: at least 2% more than `dow` on the confirmation days. If none of the four beats `dow` on the
  development days, stop there. This is the last attempt.
