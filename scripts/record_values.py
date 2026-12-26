"""Simulates 28 days of 2025 with the current policy and records what idle cars really earn."""

import json
from datetime import date

from rtd.data import ROOT, load_own
from rtd.features import Base
from rtd.forecasts import load_data
from rtd.simulate import FORECASTS, draw_days, export_day, run

f = ROOT / "config" / "value_days.json"
if not f.exists():
    f.write_text(json.dumps([str(d) for d in draw_days(date(2025, 1, 6), date(2025, 12, 20), 4)], indent=1))
days = [date.fromisoformat(d) for d in json.loads(f.read_text())]
data, own = load_data(), load_own()
base, jobs = Base(data), []
for d in days:
    out = FORECASTS / f"{d}_dow"
    if not (out / "shares.bin").exists():
        export_day(data, own, base, d, out)
    jobs.append({"key": f"{d}_dow_record", "dir": out.relative_to(ROOT), "policy": "dow_record", "dow": d.weekday() + 1})
run(jobs, ROOT / "data" / "runs_record")
