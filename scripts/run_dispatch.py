"""Profit with corrected car values, and with a better choice of the car and of the riders.
Usage: python scripts/run_dispatch.py development|learned|references|confirmation
  development   the 14 days of config/val_days.json, main policies
  learned       same days, learned values
  references    same days, other baselines
  confirmation  14 other validation days (config/val_days_2.json)"""

import json
import sys
from datetime import date

import lightgbm as lgb

from rtd.context import load_context
from rtd.data import ROOT, load_own
from rtd.forecasts import AdaptiveDowMean, DowMean, FlatMean, Ideal, load_data
from rtd.models import GBDTForecaster
from rtd.simulate import FORECASTS, draw_days, export_day, run

read = lambda f: [date.fromisoformat(d) for d in json.loads((ROOT / "config" / f).read_text())]
first, second = read("val_days.json"), ROOT / "config" / "val_days_2.json"
if not second.exists():
    second.write_text(json.dumps([str(d) for d in draw_days(date(2026, 1, 2), date(2026, 4, 28), 2, first)], indent=1))
step = sys.argv[1]
policies = {"development": ["dow", "dow_value", "dow_select", "ideal", "gbdt", "exact"],
            "learned": ["dow_learned", "dow_learnedselect", "dow_learned50", "dow_learnedselect50"],
            "references": ["flat", "adaptive", "dow_norepo", "ideal_norepo"],
            "confirmation": ["dow", "dow_value", "dow_select", "gbdt", "gbdt_select"]}.get(step, [])
data, own = load_data(), load_own()
c = json.loads((ROOT / "config" / "gbdt.json").read_text())
models = {"flat": FlatMean(data, 13), "dow": DowMean(data, 13), "adaptive": AdaptiveDowMean(data, 26, 200), "ideal": Ideal(data),
          "gbdt": GBDTForecaster(data, load_context(data.days), lgb.Booster(model_file=ROOT / "data" / "models" / "gbdt.txt"), c["start"]),
          "exact": None}
jobs = []
for p in policies:
    for d in read("val_days_2.json") if step == "confirmation" else first:
        name = p.split("_")[0]
        out = FORECASTS / f"{d}_{name}"
        if not (out / "requests.csv").exists():
            export_day(data, own, models[name], d, out)
        jobs.append({"key": f"{d}_{p}", "dir": out.relative_to(ROOT), "policy": p, "dow": d.weekday() + 1})
if jobs:
    run(jobs, ROOT / "data" / "runs_signed").to_csv(ROOT / "results" / f"dispatch_{step}.csv", index=False, float_format="%.2f")
