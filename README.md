# Does a better demand forecast make a robotaxi fleet more profitable?

An electric robotaxi fleet in Manhattan decides every 10 minutes which idle cars wait, move or charge. A linear program makes that decision from a forecast of ride requests over the next 3 hours. This project replaces the simple forecast with a machine learning model and measures both the forecast error and the profit, on six months of real trips that stayed closed until the model was frozen.

**The forecast gets clearly better. The profit does not move.**

| Test period, May to October 2026 | Weekday average | LightGBM | Difference |
|:--|--:|--:|:--|
| Forecast error (Poisson deviance, 183 days) | 2.76 | **1.90** | -31%, better on 179 days |
| Profit per day (28 simulated days) | $142,788 | $142,866 | +0.05%, 95% interval [-0.09%, +0.20%] |

The absence of gain was the prediction written down [before opening the test](results/TEST_RULES.md). Full results are in [results/TEST.md](results/TEST.md).

## The forecast

![Weekly forecast error of three forecasts from May to October 2026](docs/img/forecast_error.png)

The model also beats a much stronger baseline, the weekday average scaled by how busy the last 3 hours were: 1.90 against 2.20, better on 149 days of 183 and in each of the six months. The lead is small in October.

It helps most on unusual days. Labor Day is the day with the largest gain over that baseline, so it shows the model at its best:

![Real and predicted trips on Labor Day 2026](docs/img/labor_day.png)

**Model.** LightGBM with a Poisson loss, trained on 3.5 million rows (January 2025 to February 2026). It predicts trips by zone (29 zones) and 10-minute slot, up to 3 hours ahead. It starts from the scaled weekday average and learns the correction. This start matters because trees cannot predict below the levels they were trained on, and the first version failed on snow days.

**What it uses.** Removing the operator's own recent requests raises the validation error by 0.96, and removing the calendar by 0.06. Weather forecasts and city event permits bring nothing measurable.

## The profit

![Effect of repositioning, perfect information and LightGBM on daily profit](docs/img/profit.png)

*The first three lines come from 14 validation days, the last one from the 28 test days. "Not achievable" means that the forecast reads the future, to give an upper reference.*

- **The real demand level of each zone, known in advance, is worth about nothing** (+0.07%, interval [-0.51%, +0.66%]). A better forecast of the average has almost no room to help.
- **Demand is thin.** A fleet with 5% of the market gets about 2 requests per zone every 10 minutes. Most of the uncertainty is in who asks for a car and when, which no forecast of the average can remove.
- **Knowing every single request would bring 2.3%.** That is the ceiling for this fleet and this controller.
- **Moving idle cars is what pays**: 6% more profit than sending empty cars only to the depots, and a simple weekday average is enough to do it.

I also tried to use learned values to choose which car serves which rider. The best version gained 0.3% on the development days and 0.01% on the confirmation days, so I stopped there ([details](results/DISPATCH.md)).

## How the test was kept honest

- **Split by date.** Training on 2025, tuning on January to April 2026, test on May to October 2026. After tuning, one last training with the same settings up to February 2026.
- **Locked test months.** The code refuses to download them until the freeze. The model, the 28 days and the rules were committed first (tag `frozen-before-test`), and the test script stops if a frozen file changes.
- **No information from the future.** A test replaces everything after the decision time with wrong values and checks that the forecast does not move. It runs on synthetic data, on validation days and on test days.
- **Publication delay.** Market totals are used only 60 days after the fact. Weather inputs are forecasts issued the day before, not observations.
- **Same riders and cars for both policies.** Differences are paired by day and intervals are computed over days.

Two errors were found along the way and corrected before the test. Car values had lost their sign on some weekdays, and they jumped at midnight. All the main comparisons were run again. The earlier result files carry a note.

## Limits

- The TLC data only contain completed trips. Requests that nobody served are missing.
- The operator is simulated. It receives a random 5% of Uber and Lyft trips with 150 cars, and travel times do not change with traffic. The result may differ for another fleet size or market share.
- The TLC sometimes publishes later than 60 days, so all forecasts, baselines included, are a little optimistic.
- The city's file of past event permits stops in August 2026. The model saw no event in September and October.
- The test period has now been used. Any new idea needs new months.

## Running it

Python 3.11+, Julia 1.10+ and a Gurobi license (free for academics).

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev,figures]"
julia --project -e 'using Pkg; Pkg.instantiate()'
.venv/bin/python -m pytest                                    # tests of the forecasts
julia --project tests/test_replay.jl                          # tests of the simulator

.venv/bin/python scripts/fetch_trips.py 2024-10 2026-04       # one raw file at a time per worker, then reduced
.venv/bin/python scripts/fetch_context.py                     # weather forecasts and event permits
.venv/bin/python scripts/run_potential.py 13 13               # tables of the simulator, then 98 simulated days
.venv/bin/python scripts/train_gbdt.py grid
.venv/bin/python scripts/train_gbdt.py start
```

The final model is in `config/model_final.txt`. `scripts/open_test_period.py` runs the test. It compares fingerprints that include files computed by Gurobi, so it may refuse to run on another machine.

| Folder | Content |
|:--|:--|
| `rtd/` | data, features, forecasts, model, comparison of policies |
| `engine/` | linear program and minute-by-minute simulator (Julia, JuMP) |
| `scripts/` | one script per step |
| `config/` | settings, simulated days, final model, fingerprints |
| `results/` | every table and the notes of each step, failures included |
| `docs/` | [input format](docs/input_format.md), to use another city's data |

## Credits

The fleet model, the simulator and the rolling-horizon policy come from [robotaxi-fleet-optimization](https://github.com/aaronatlan/robotaxi-fleet-optimization), a term project for MIT 15.C57 by Solal Abitbol, Ismail Ameur and Aaron Atlan. Everything about forecasting, and the changes to the engine it required, is by Aaron Atlan.

Data: [NYC TLC trip records](https://www.nyc.gov/site/tlc/about/tlc-trip-record-data.page), [Open-Meteo](https://open-meteo.com), [NYC Open Data](https://opendata.cityofnewyork.us), [NYISO](https://www.nyiso.com). MIT license.
