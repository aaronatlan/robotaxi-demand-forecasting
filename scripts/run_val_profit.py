"""Profit of the LightGBM forecast on the 14 validation days already used in results/potential.csv."""

import json
from datetime import date

import lightgbm as lgb
import pandas as pd

from rtd.context import load_context
from rtd.data import ROOT, load_own
from rtd.forecasts import load_data
from rtd.models import GBDTForecaster
from rtd.simulate import FORECASTS, export_day, run

days = [date.fromisoformat(d) for d in json.loads((ROOT / "config" / "val_days.json").read_text())]
data, own = load_data(), load_own()
model = GBDTForecaster(data, load_context(data.days), lgb.Booster(model_file=ROOT / "data" / "models" / "gbdt.txt"),
                       json.loads((ROOT / "config" / "gbdt.json").read_text())["start"])
jobs = []
for d in days:
    out = FORECASTS / f"{d}_gbdt"
    export_day(data, own, model, d, out)
    jobs.append({"key": f"{d}_gbdt", "dir": out.relative_to(ROOT), "policy": "gbdt", "dow": d.weekday() + 1})
r = run(jobs, ROOT / "data" / "runs_val_gbdt")
r = pd.concat([pd.read_csv(ROOT / "results" / "potential.csv"), r])
r.sort_values(["day", "policy"]).to_csv(ROOT / "results" / "validation_profit.csv", index=False, float_format="%.2f")
