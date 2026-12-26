"""Chooses the window and the shrinkage of the baselines on the validation months.
Every setting tried is written to results/baselines_val.csv, not only the best one."""

import pandas as pd

from rtd.data import ROOT, SHARE
from rtd.evaluate import poisson_deviance
from rtd.forecasts import AdaptiveDowMean, DowMean, FlatMean, H, load_data
from rtd.splits import is_dst_day, split_of

data = load_data()
val = [d for d in data.days if split_of(d) == "val" and not is_dst_day(d) and data.index[d] + 1 < len(data.days)]


def score(m):
    """Deviance against the whole market, mean over days; one decision every hour."""
    out = []
    for d in val:
        i = data.index[d]
        two = data.total[i:i + 2].reshape(-1, data.total.shape[2])
        out.append(sum(poisson_deviance(two[s - 1:s - 1 + H], m.predict(d, s) / SHARE) for s in range(1, 145, 6)) / 24)
    return pd.Series(out)


rows = []
for w in (4, 8, 13, 26):
    for name, m in [("flat_mean", FlatMean(data, w)), ("dow_mean", DowMean(data, w))] + [
            (f"adaptive_k{k}", AdaptiveDowMean(data, w, k)) for k in (50, 200, 800)]:
        s = score(m)
        rows.append({"model": name, "weeks": w, "deviance": s.mean(), "se_days": s.std() / len(s) ** .5, "days": len(s)})
r = pd.DataFrame(rows).sort_values("deviance")
r.to_csv(ROOT / "results" / "baselines_val.csv", index=False, float_format="%.4f")
print(r.to_string(index=False))
