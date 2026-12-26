"""How much is a better forecast worth? Baselines against the ideal forecast on 14 validation days.
Usage: python scripts/run_potential.py WEEKS_FLAT WEEKS_DOW [--export]"""

import json
import sys
from datetime import date

from rtd.data import ROOT, load_own
from rtd.forecasts import AdaptiveDowMean, DowMean, FlatMean, Ideal, load_data
from rtd.simulate import FORECASTS, draw_days, export_day, export_tables, run, write_jobs

days_file = ROOT / "config" / "val_days.json"
if not days_file.exists():
    days_file.write_text(json.dumps([str(d) for d in draw_days(date(2026, 1, 2), date(2026, 4, 28), 2)], indent=1))
days = [date.fromisoformat(d) for d in json.loads(days_file.read_text())]

data, own = load_data(), load_own()
export_tables(data)
models = {"flat": FlatMean(data, int(sys.argv[1])), "dow": DowMean(data, int(sys.argv[2])), "adaptive": AdaptiveDowMean(data, 26, 200),
          "ideal": Ideal(data), "exact": None}
jobs = []
for d in days:
    for name, m in models.items():
        out = FORECASTS / f"{d}_{name}"
        export_day(data, own, m, d, out)
        for policy in [name] + ([f"{name}_norepo"] if name in ("dow", "ideal") else []):
            jobs.append({"key": f"{d}_{policy}", "dir": out.relative_to(ROOT), "policy": policy, "dow": d.weekday() + 1})
out = ROOT / "data" / "runs_potential"
if "--export" in sys.argv:          # on a cluster: export, run scripts/slurm_days.sh, then call again
    print(write_jobs(jobs, out))
else:
    run(jobs, out).to_csv(ROOT / "results" / "potential.csv", index=False, float_format="%.2f")
