"""The test period, May to October 2026, opened once. Rules in results/TEST_RULES.md.
Usage: python scripts/open_test_period.py download|forecast|profit"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtd.context import DIR, fetch, load_context
from rtd.data import ROOT, SHARE, fetch_month, load_own
from rtd.evaluate import poisson_deviance
from rtd.forecasts import AdaptiveDowMean, DowMean, FlatMean, load_data
from rtd.frozen import leaks, verify
from rtd.models import GBDTForecaster, predict_total, rows
from rtd.simulate import FORECASTS, export_day, run
from rtd.splits import TEST_END, TEST_START, TRAIN_START, is_dst_day, months, split_of

verify()
step, RESULTS = sys.argv[1], ROOT / "results"
if step == "download":
    before = pd.read_csv(DIR / "weather.csv")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch_month, months("2026-05", "2026-10")))
    fetch(TRAIN_START, TEST_END)
    after = pd.read_csv(DIR / "weather.csv")
    print("weather before May unchanged:", before.equals(after[:len(before)]))
    print("missing weather values:", int(after.isna().sum().sum()))
data = load_data()
test = [d for d in data.days if split_of(d) == "test"]
if step == "download":
    t, o = data.total[-len(test):], data.own[-len(test):]
    r = pd.DataFrame({"month": [str(d)[:7] for d in test], "trips": t.sum(axis=(1, 2)), "own": o.sum(axis=(1, 2)),
                      "empty_slots": (t.sum(axis=2) == 0).sum(axis=1)}).groupby("month").agg(
        days=("trips", "size"), trips=("trips", "sum"), own=("own", "sum"), smallest_day=("trips", "min"), empty_slots=("empty_slots", "sum"))
    print(r.assign(share=r.own / r.trips).to_string())
    sys.exit()

context = load_context(data.days)
booster = lgb.Booster(model_file=ROOT / "config" / "model_final.txt")
start = json.loads((ROOT / "config" / "gbdt.json").read_text())["start"]
make = lambda d: GBDTForecaster(d, context, booster, start)
model, dow = make(data), DowMean(data, 13)

if step == "forecast":
    days = [d for d in test if not is_dst_day(d) and d < test[-1]]
    found = leaks(data, make, days[::30])
    assert not found, found
    print(f"no leak on {len(days[::30])} test days", flush=True)
    hourly = np.arange(1, 145, 6)
    X, y, base, when = rows(model.features, days, set(data.days), slots=hourly)
    mu = {"gbdt": predict_total(booster, X, base)}
    for name, m in (("flat", FlatMean(data, 13)), ("dow", dow), ("adaptive", AdaptiveDowMean(data, 26, 200))):
        mu[name] = np.concatenate([np.stack([m.predict(d, s) for s in hourly]).ravel() / SHARE for d in days])
    r = pd.DataFrame({k: [poisson_deviance(y[when == data.index[d]], v[when == data.index[d]]) for d in days] for k, v in mu.items()},
                     index=pd.Index(days, name="day"))
    r.to_csv(RESULTS / "test_forecast.csv", float_format="%.4f")
    print(r.mean())
else:
    own, jobs = load_own(), []
    for d in map(date.fromisoformat, json.loads((ROOT / "config" / "test_days.json").read_text())):
        for name, m in (("dow", dow), ("gbdt", model)):
            out = FORECASTS / f"{d}_{name}"
            export_day(data, own, m, d, out)
            jobs.append({"key": f"{d}_{name}", "dir": out.relative_to(ROOT), "policy": name, "dow": d.weekday() + 1})
    run(jobs, ROOT / "data" / "runs_test").to_csv(RESULTS / "test_profit.csv", index=False, float_format="%.2f")
