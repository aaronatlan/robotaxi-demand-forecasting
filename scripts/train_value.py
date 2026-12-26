"""Learns the value of an idle car from the recorded days of 2025 (scripts/record_values.py).
Days are split, never rows: cars of the same day share the same riders."""

import json
import re

import lightgbm as lgb
import numpy as np
import pandas as pd

from rtd.data import ROOT

names = re.search(r"VALUE_INPUTS = \[(.*?)\]", (ROOT / "engine" / "learned.jl").read_text(), re.S)[1]
names = [n.strip().strip('"') for n in names.replace("\n", " ").split(",")]
days = json.loads((ROOT / "config" / "value_days.json").read_text())
A = [np.fromfile(ROOT / "data" / "runs_record" / f"{d}_dow_record.bin", "float32").reshape(-1, len(names) + 1) for d in days]
print(f"{sum(map(len, A)):,} rows, mean income {60 * sum(a[:, -1].sum() for a in A) / sum(a[:, 0].sum() for a in A):.1f} $/h")
held = set(range(3, len(days), 4))                    # one day in four
split = lambda part: np.concatenate([a for i, a in enumerate(A) if (i in held) == part])
T, V = split(False), split(True)
curve = lambda M: pd.Series(np.clip(M[:, 0] // 20, 0, 9) * 1000 + M[:, 1] // 6)      # window and hour only
means = pd.Series(T[:, -1]).groupby(curve(T)).mean()
simple = curve(V).map(means).fillna(T[:, -1].mean()).to_numpy()
mse = lambda p: ((V[:, -1] - p) ** 2).mean()
rows, best = [], None
for leaves in (15, 63):
    for low in (500, 5000):
        p = dict(objective="regression", num_leaves=leaves, learning_rate=.05, min_data_in_leaf=low, verbose=-1, seed=0,
                 num_threads=6, deterministic=True, force_row_wise=True)
        b = lgb.train(p, lgb.Dataset(T[:, :-1], T[:, -1], feature_name=names), 600,
                      valid_sets=[lgb.Dataset(V[:, :-1], V[:, -1])], callbacks=[lgb.early_stopping(30, verbose=False)])
        m = mse(b.predict(V[:, :-1]))
        rows.append(dict(num_leaves=leaves, min_data_in_leaf=low, trees=b.best_iteration, mse=m, r2_beyond_time=1 - m / mse(simple)))
        if best is None or m < best[0]:
            best = m, p, b
r = pd.DataFrame(rows).sort_values("mse")
r.to_csv(ROOT / "results" / "value_model.csv", index=False, float_format="%.4f")
print(r.to_string(index=False), f"\nvariance {V[:, -1].var():.0f}, time and window only {mse(simple):.0f}")
b = best[2]
print(pd.Series(b.feature_importance("gain", b.best_iteration), names).sort_values(ascending=False).round(0).to_string())
q = b.predict(V[:, :-1])
bins = pd.qcut(q, 8)
print(pd.DataFrame({"predicted": q, "real": V[:, -1]}).groupby(bins, observed=True).mean().round(1))
full = np.concatenate(A)                               # same setting, all the days
lgb.train(best[1], lgb.Dataset(full[:, :-1], full[:, -1], feature_name=names), b.best_iteration).save_model(ROOT / "data" / "models" / "value.txt")
