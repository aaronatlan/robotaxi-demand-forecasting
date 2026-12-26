"""Inputs of the demand model, all known at the start of the decision slot.

  - own requests: windows that end at the decision slot or before
  - market totals: only through DowMean, which stops 60 days before
  - target slot: calendar, weather forecast issued the day before, permitted events
"""

from datetime import date, timedelta

import numpy as np

from .context import Context
from .data import SHARE, SLOTS, ZONES
from .forecasts import DELAY, H, Data, DowMean

GROUPS = {
    "core": ["zone", "slot", "horizon", "log_base"],
    "calendar": ["dow", "holiday", "near_holiday", "school_break"],
    "weather": ["temp", "rain", "snow", "snow_24h"],
    "events": ["major_here", "major_city", "street_here"],
    "recent": ["city_30min", "city_1h", "city_3h", "city_24h", "zone_1h", "zone_3h",
               "city_7d", "zone_7d", "zone_28d", "zone_same_time_day", "zone_same_time_weeks"],
}
NAMES = [n for g in GROUPS.values() for n in g]
CATEGORICAL = ["zone", "dow"]
WEEK = 7 * SLOTS


class Base(DowMean):
    """DowMean over 13 weeks, or over the weeks available in early 2025."""

    def __init__(self, data: Data):
        super().__init__(data, 13)

    def profile(self, day, target):
        self.weeks = min(13, (self.data.index[day] - DELAY + 1) // 7)
        return super().profile(day, target)


def log_ratio(seen, usual, k):
    """How busy it was compared with the average, pulled towards 0 when there are few requests."""
    return np.log((seen + k) / (usual + k))


class Features:
    """start: where the model starts from, "dow" (weekday average) or "adaptive" (the same, scaled by the
    operator's last 3 hours). Trees cannot go below the levels seen in training, a scaled start can."""

    def __init__(self, data: Data, context: Context, start: str = "dow"):
        self.data, self.ctx, self.base, self.start = data, context, Base(data), start
        own = data.own.reshape(-1, ZONES)
        self.cum = np.concatenate([np.zeros((1, ZONES), dtype="int64"), own.cumsum(axis=0)])

    def seen(self, a, b):
        """Own requests by zone in the absolute slots [a, b)."""
        return self.cum[b] - self.cum[a]

    def build(self, day: date, slots: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Features [slots, horizon, zone, feature] and market starting rate [slots, horizon, zone]."""
        i, slots, c = self.data.index[day], np.asarray(slots), self.ctx
        now = i * SLOTS + slots - 1                               # first slot not observed yet
        ahead = (slots - 1)[:, None] + np.arange(H)               # target slot, from 0 on `day`
        ti, ts = i + ahead // SLOTS, ahead % SLOTS
        usual = {k: self.base.profile(day, day + timedelta(days=k)) for k in range(-7, 2)}
        two = np.concatenate([usual[0], usual[1]])
        rate = two[ahead]                                         # operator units
        x = {}

        full = lambda a: np.broadcast_to(a, (len(slots), H, ZONES))
        per_slot, per_target = (lambda a: full(a[:, None, None])), (lambda a: full(a[:, :, None]))
        x["zone"], x["slot"] = full(np.arange(ZONES)), per_target(ts)
        x["horizon"] = full(np.arange(H)[None, :, None])
        x["log_base"] = np.log(np.maximum(rate / SHARE, .05))

        for name in ("dow", "holiday", "near_holiday", "school_break"):
            x[name] = per_target(getattr(c, name)[ti])
        w = c.weather
        hour = ti * 24 + ts // 6
        for k, name in enumerate(("temp", "rain", "snow")):
            x[name] = per_target(w[ti, ts // 6, k])
        snow = w[:, :, 2].ravel()
        x["snow_24h"] = per_target(sum(snow[np.maximum(hour - k, 0)] for k in range(24)))
        ev = c.events[ti, ts]                                     # [slots, horizon, zone, kind]
        x["major_here"], x["street_here"] = ev[..., 0], ev[..., 1]
        x["major_city"] = per_target(ev[..., 0].sum(axis=2))

        # own requests of the last minutes and hours, against the average of the same slots
        past = np.concatenate([np.zeros((1, ZONES)), np.concatenate([usual[-1], usual[0]]).cumsum(axis=0)])
        p = SLOTS + slots - 1
        for name, n, k in (("30min", 3, 50), ("1h", 6, 100), ("3h", 18, 200), ("24h", 144, 200)):
            s, u = self.seen(now - n, now), past[p] - past[p - n]
            x[f"city_{name}"] = per_slot(log_ratio(s.sum(axis=1), u.sum(axis=1), k))
            if name in ("1h", "3h"):
                x[f"zone_{name}"] = full(log_ratio(s, u, 20)[:, None, :])

        # level of the last complete days: more recent than the published totals
        week = sum(usual[-k].sum(axis=0) for k in range(1, 8))
        start = i * SLOTS
        s7, s28 = self.seen(start - WEEK, start), self.seen(start - 4 * WEEK, start)
        x["city_7d"] = full(log_ratio(s7.sum(), week.sum(), 200))
        x["zone_7d"] = full(log_ratio(s7, week, 50))
        x["zone_28d"] = full(log_ratio(s28, 4 * week, 50))

        # same time of day, one hour around the target: yesterday, and the last 4 same weekdays
        t = i * SLOTS + ahead
        near = 13 * rate
        x["zone_same_time_day"] = log_ratio(self.seen(t - SLOTS - 6, t - SLOTS + 7), near, 10)
        x["zone_same_time_weeks"] = log_ratio(sum(self.seen(t - k * WEEK - 6, t - k * WEEK + 7) for k in range(1, 5)),
                                              4 * near, 10)
        return np.stack([x[n] for n in NAMES], axis=-1).astype("float32"), \
            np.maximum(rate / SHARE, .05) * (np.exp(x["city_3h"]) if self.start == "adaptive" else 1)
