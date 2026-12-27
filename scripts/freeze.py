"""Last step before the test: final training, leak check on the real data, test days, fingerprints.
Settings are those of config/gbdt.json. The training stops on February 28, 2026: on May 1, with a delay of
60 days, the operator knows the market up to March 2."""

import json
from datetime import date

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtd.context import load_context
from rtd.data import FROZEN, ROOT, SHARE
from rtd.evaluate import poisson_deviance
from rtd.features import Features
from rtd.forecasts import AdaptiveDowMean, DowMean, load_data
from rtd.frozen import fingerprints, leaks
from rtd.models import GBDTForecaster, columns, dataset, predict_total, rows
from rtd.simulate import draw_days
from rtd.splits import TEST_START, TRAIN_START, is_dst_day

LAST = date(2026, 2, 28)
MODEL = ROOT / "config" / "model_final.txt"
assert not FROZEN.exists(), "already frozen"
data = load_data()
assert data.days[-1] < TEST_START
context = load_context(data.days)
c = json.loads((ROOT / "config" / "gbdt.json").read_text())
start, trees = c.pop("start"), c.pop("trees")
features = Features(data, context, start)

train = [d for d in data.days if TRAIN_START <= d <= LAST and not is_dst_day(d)]
X, y, base, _ = rows(features, train, set(train), per_slot=2)
p = {"objective": "poisson", "verbose": -1, "num_threads": 3, "seed": 0, "deterministic": True, "force_row_wise": True, **c}
lgb.train(p, dataset(X, y, base, columns()), trees).save_model(MODEL)
model = lgb.Booster(model_file=MODEL)
print(f"{len(y):,} training rows, {trees} trees", flush=True)

# March and April are outside the training: only a check that the final training went well, nothing is chosen here
check = [d for d in data.days if d > LAST and not is_dst_day(d) and d < data.days[-1]]
hourly = np.arange(1, 145, 6)
X, y, base, when = rows(features, check, set(data.days), slots=hourly)
old = lgb.Booster(model_file=ROOT / "data" / "models" / "gbdt.txt")
mu = {"final": predict_total(model, X, base), "trained_on_2025": predict_total(old, X, base)}
for name, m in (("dow", DowMean(data, 13)), ("adaptive", AdaptiveDowMean(data, 26, 200))):
    mu[name] = np.concatenate([np.stack([m.predict(d, s) for s in hourly]).ravel() / SHARE for d in check])
print(pd.Series({k: np.mean([poisson_deviance(y[when == i], v[when == i]) for i in np.unique(when)]) for k, v in mu.items()}),
      f"{len(check)} days", flush=True)

found = leaks(data, lambda d: GBDTForecaster(d, context, model, start), check[::12])
assert not found, found
print(f"no leak on {len(check[::12])} real days", flush=True)

days = draw_days(TEST_START, date(2026, 10, 30), 4, per_week=2)
(ROOT / "config" / "test_days.json").write_text(json.dumps([str(d) for d in days], indent=1))
FROZEN.write_text(json.dumps({
    "rules": "results/TEST_RULES.md", "main_measure": "mean paired difference of daily profit, gbdt - dow, 28 days",
    "trained_until": str(LAST), "sha256": fingerprints()}, indent=1))
