"""Gradient boosting on top of the weekday average.

The target is the whole market's trips, less noisy than the operator's 5%. The weekday average,
scaled or not by the last 3 hours, is the starting point (init_score): the trees only learn the difference.
"""

from datetime import date, timedelta

import lightgbm as lgb
import numpy as np

from .context import Context
from .data import SHARE, SLOTS, ZONES
from .features import CATEGORICAL, GROUPS, NAMES, Features
from .forecasts import H, Data, Forecaster


def columns(without: str | None = None) -> list[int]:
    """Columns kept when one group of features is left out."""
    return [k for k, n in enumerate(NAMES) if without is None or n not in GROUPS[without]]


def rows(features: Features, days: list[date], allowed: set[date], slots=None, per_slot: int | None = None, seed: int = 0):
    """Matrix, market counts, base rate and issue day. A row is kept only if its target day is in `allowed`."""
    data, rng = features.data, np.random.default_rng(seed)
    X, y, base, when = [], [], [], []
    for day in days:
        s = np.arange(1, SLOTS + 1) if slots is None else np.asarray(slots)
        f, b = features.build(day, s)
        ahead = (s - 1)[:, None] + np.arange(H)
        keep = np.array([day in allowed, day + timedelta(days=1) in allowed])[ahead // SLOTS]
        if per_slot:
            order = rng.random((len(s), H)).argsort(axis=1)
            keep = keep & (order < per_slot)
        i = data.index[day]
        a, h = np.nonzero(keep)
        t = ahead[a, h]
        X.append(f[a, h].reshape(-1, len(NAMES)))
        y.append(data.total[i + t // SLOTS, t % SLOTS].ravel())
        base.append(b[a, h].ravel())
        when.append(np.full(len(a) * ZONES, i))
    return np.concatenate(X), np.concatenate(y), np.concatenate(base), np.concatenate(when)


def dataset(X, y, base, cols, reference=None) -> lgb.Dataset:
    names = [NAMES[k] for k in cols]
    return lgb.Dataset(X[:, cols], label=y, init_score=np.log(base), feature_name=names, reference=reference,
                       categorical_feature=[n for n in CATEGORICAL if n in names], free_raw_data=False)


def predict_total(booster: lgb.Booster, X, base) -> np.ndarray:
    cols = [NAMES.index(n) for n in booster.feature_name()]
    return base * np.exp(booster.predict(X[:, cols], raw_score=True))


class GBDTForecaster(Forecaster):
    def __init__(self, data: Data, context: Context, booster: lgb.Booster, start: str = "dow"):
        super().__init__(data)
        self.features, self.booster = Features(data, context, start), booster

    def predict(self, day, slot):
        X, base = self.features.build(day, [slot])
        return SHARE * predict_total(self.booster, X.reshape(-1, X.shape[-1]), base.ravel()).reshape(H, ZONES)
