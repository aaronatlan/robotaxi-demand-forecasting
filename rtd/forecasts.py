"""Forecasts of the operator's requests by zone over the next 3 hours.

What a forecast made on `day` at the start of `slot` may use:
  - the operator's own requests, strictly before that slot;
  - the whole market's trips, published by the TLC with a delay: up to `day` - 60 only.
Ideal is the one exception: it reads the future on purpose, to give an upper reference.
"""

from datetime import date, timedelta
from functools import partial

import numpy as np
import pandas as pd

from . import splits
from .data import SHARE, SLOTS, ZONES

H = 18           # horizon: 18 slots of 10 minutes
DELAY = 60       # days before the market total is published


class Data:
    def __init__(self, days: list[date], total: np.ndarray, own: np.ndarray, od: pd.DataFrame):
        self.days, self.total, self.own, self.od = days, total, own, od
        self.index = {d: i for i, d in enumerate(days)}
        assert days[-1] - days[0] == timedelta(days=len(days) - 1), "days must be consecutive"

    def published(self, day: date, weeks: int) -> range:
        """Indices of the last `weeks` weeks of market totals known on `day`."""
        end = self.index[day] - DELAY
        start = end - 7 * weeks + 1
        if start < 0:
            raise ValueError(f"not enough history before {day}")
        return range(start, end + 1)


def load_data() -> Data:
    from . import data as d
    days, total = d.load_total()
    return Data(days, total, d.count_cube(d.load_own(), days), d.load_total_od())


class Forecaster:
    """predict(day, slot) -> expected operator requests, shape (18 slots ahead, 29 zones)."""

    uses_future = False

    def __init__(self, data: Data):
        self.data = data
        self._cache = {}

    def profile(self, day: date, target: date) -> np.ndarray:
        """Expected requests of the whole day `target`, as known on `day`."""
        raise NotImplementedError

    def predict(self, day: date, slot: int) -> np.ndarray:
        two = np.concatenate([self.profile(day, day), self.profile(day, day + timedelta(days=1))])
        return two[slot - 1:slot - 1 + H]


class DowMean(Forecaster):
    """Average of the same weekday over the last published weeks, holidays excluded."""

    def __init__(self, data: Data, weeks: int = 13):
        super().__init__(data)
        self.weeks = weeks

    def same_kind(self, d: date, target: date) -> bool:
        return d.weekday() == target.weekday()

    def profile(self, day, target):
        key = (day, target)
        if key not in self._cache:
            idx = [i for i in self.data.published(day, self.weeks)
                   if splits.is_ordinary(self.data.days[i]) and self.same_kind(self.data.days[i], target)]
            self._cache[key] = SHARE * self.data.total[idx].mean(axis=0)
        return self._cache[key]


class FlatMean(DowMean):
    """One average day for every day of the week, as in the original project."""

    def same_kind(self, d, target):
        return True


class AdaptiveDowMean(DowMean):
    """DowMean scaled by how busy the operator's last 3 hours were compared with that average."""

    def __init__(self, data: Data, weeks: int = 13, k: float = 200):
        super().__init__(data, weeks)
        self.k = k

    def level(self, day: date, slot: int) -> float:
        i, prev = self.data.index[day], day - timedelta(days=1)
        seen = np.concatenate([self.data.own[i - 1], self.data.own[i, :slot - 1]])[-H:]
        usual = np.concatenate([self.profile(day, prev), self.profile(day, day)[:slot - 1]])[-H:]
        return (seen.sum() + self.k) / (usual.sum() + self.k)

    def predict(self, day, slot):
        return super().predict(day, slot) * self.level(day, slot)


class Ideal(Forecaster):
    """5% of the trips that will really happen. Reads the future: reference only."""

    uses_future = True

    def profile(self, day, target):
        return SHARE * self.data.total[self.data.index[target]]


def dest_shares(data: Data, day: date, target: date, weeks: int = 13) -> np.ndarray:
    """Share of each destination, by [hour, origin, destination], weekdays and weekends apart."""
    known = {data.days[i] for i in data.published(day, min(weeks, (data.index[day] - DELAY + 1) // 7))}
    od = data.od
    d = od.day.dt.date
    weekend = target.weekday() >= 5
    kind = od.day.dt.day_of_week.ge(5).eq(weekend)
    x = od[d.isin(known) & kind]
    n = np.zeros((24, ZONES, ZONES))
    np.add.at(n, (x.hour.to_numpy(int), x.origin.to_numpy(int) - 1, x.destination.to_numpy(int) - 1), x.n.to_numpy(float))
    allday = n.sum(axis=0) + 1e-6
    n += 5 * allday / allday.sum(axis=1, keepdims=True)      # a rare origin leans on its all-day shares
    return n / n.sum(axis=2, keepdims=True)


# Every honest model is listed here and must pass tests/test_no_future.py.
ALL_FORECASTERS = [
    partial(FlatMean, weeks=4),
    partial(DowMean, weeks=4),
    partial(AdaptiveDowMean, weeks=4, k=50),
]
