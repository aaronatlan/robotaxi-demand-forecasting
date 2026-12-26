"""Trains LightGBM on 2025, tunes it on January to April 2026, then removes one group of inputs at a time.
Every setting tried is written to results/. Usage: python scripts/train_gbdt.py [grid|start|ablation]
"start" tries the best setting again from the adaptive average, and keeps it if it is better."""

import itertools
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtd.context import load_context
from rtd.data import ROOT, SHARE
from rtd.evaluate import poisson_deviance
from rtd.features import GROUPS, NAMES, Features
from rtd.forecasts import AdaptiveDowMean, DowMean, load_data
from rtd.models import columns, dataset, predict_total, rows
from rtd.splits import is_dst_day, split_of

RESULTS, MODELS = ROOT / "results", ROOT / "data" / "models"
MODELS.mkdir(parents=True, exist_ok=True)
data = load_data()
mode, config = sys.argv[1], ROOT / "config" / "gbdt.json"
best = json.loads(config.read_text()) if mode != "grid" else {}
best.pop("trees", None)
start = "adaptive" if mode == "start" else best.pop("start", "dow")
best.pop("start", None)
context = load_context(data.days)
features = Features(data, context, start)
train_days = [d for d in data.days if split_of(d) == "train" and not is_dst_day(d)]
val_days = [d for d in data.days if split_of(d) == "val" and not is_dst_day(d) and data.index[d] + 1 < len(data.days)]
hourly = np.arange(1, 145, 6)
T = rows(features, train_days, set(train_days), per_slot=2)
V = rows(features, val_days, set(data.days), slots=hourly)          # same decisions as tune_baselines.py
print(f"{len(T[1]):,} training rows, {len(V[1]):,} validation rows, {len(val_days)} validation days", flush=True)


def by_day(mu) -> pd.Series:
    return pd.Series({data.days[i]: poisson_deviance(V[1][V[3] == i], mu[V[3] == i]) for i in np.unique(V[3])})


def fit(params: dict, without=None):
    t, cols = time.time(), columns(without)
    # without the recent requests, the start cannot use them either
    bt, bv = ((np.exp(M[0][:, NAMES.index("log_base")].astype(float)) if without == "recent" else M[2]) for M in (T, V))
    p = {"objective": "poisson", "metric": "poisson", "verbose": -1, "num_threads": 3, "seed": 0,
         "deterministic": True, "force_row_wise": True, **params}
    tr = dataset(T[0], T[1], bt, cols)
    b = lgb.train(p, tr, 1500, valid_sets=[dataset(V[0], V[1], bv, cols, tr)], callbacks=[lgb.early_stopping(50, verbose=False)])
    s = by_day(predict_total(b, V[0], bv))
    print(params, without, b.best_iteration, round(s.mean(), 4), f"{time.time() - t:.0f} s", flush=True)
    return b, s


if mode == "grid":
    grid = [dict(num_leaves=a, learning_rate=b, min_data_in_leaf=c)
            for a, b, c in itertools.product((31, 127), (.03, .1), (200, 1000))]
    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(fit, grid))
    r = pd.DataFrame([{**g, "trees": b.best_iteration, "deviance": s.mean(), "se_days": s.sem(), "days": len(s)}
                      for g, (b, s) in zip(grid, out)])
    r.sort_values("deviance").to_csv(RESULTS / "gbdt_val.csv", index=False, float_format="%.4f")
    k = int(r.deviance.idxmin())
    out[k][0].save_model(MODELS / "gbdt.txt", num_iteration=out[k][0].best_iteration)
    config.write_text(json.dumps({"start": start, **grid[k], "trees": int(out[k][0].best_iteration)}, indent=1))
    days = pd.DataFrame({"gbdt": out[k][1]})
    for name, m in (("dow", DowMean(data, 13)), ("adaptive", AdaptiveDowMean(data, 26, 200))):
        days[name] = by_day(np.concatenate([np.stack([m.predict(d, s) for s in hourly]).ravel() / SHARE for d in val_days]))
    days.to_csv(RESULTS / "deviance_by_day_val.csv", index_label="day", float_format="%.4f")
    print(r.sort_values("deviance").to_string(index=False), "\n", days.mean())
elif mode == "start":
    b, s = fit(best)
    days = pd.read_csv(RESULTS / "deviance_by_day_val.csv", index_col="day")
    days["gbdt_adaptive_start"] = s.to_numpy()
    days.to_csv(RESULTS / "deviance_by_day_val.csv", float_format="%.4f")
    print(days.mean())
    if s.mean() < days["gbdt"].mean():
        b.save_model(MODELS / "gbdt.txt", num_iteration=b.best_iteration)
        config.write_text(json.dumps({"start": start, **best, "trees": int(b.best_iteration)}, indent=1))
else:
    groups = [g for g in GROUPS if g != "core"]
    with ThreadPoolExecutor(2) as pool:
        out = list(pool.map(lambda g: fit(best, g)[1], [None] + groups))
    full = out[0]
    r = pd.DataFrame([{"removed": g, "deviance": s.mean(), "increase": (s - full).mean(), "se_increase": (s - full).sem(),
                       "worst_day": (s - full).idxmax(), "increase_without_worst_day": (s - full).drop((s - full).idxmax()).mean()}
                      for g, s in zip(groups, out[1:])])
    r.to_csv(RESULTS / "ablation_val.csv", index=False, float_format="%.4f")
    print(r.to_string(index=False))
