from datetime import date, timedelta

import numpy as np

from rtd import splits
from rtd.forecasts import AdaptiveDowMean, Data, DowMean, FlatMean, Ideal, dest_shares

FRI = date(2025, 7, 18)


def test_late_evening_targets_next_day(data):
    m = DowMean(data, weeks=4)
    late = m.predict(FRI, 141)                           # slots 141-144, then 14 slots of Saturday
    assert np.allclose(late[:4], m.profile(FRI, FRI)[140:])
    assert np.allclose(late[4:], m.profile(FRI, FRI + timedelta(days=1))[:14])
    assert late[4:].mean() > late[:4].mean()             # Saturday is busier in the synthetic data


def test_dow_mean_by_hand(data):
    end = data.index[FRI] - 60
    fridays = [i for i in range(end - 27, end + 1) if data.days[i].weekday() == 4]
    assert len(fridays) == 4
    want = .05 * data.total[fridays].mean(axis=0)[59:77]
    assert np.allclose(DowMean(data, weeks=4).predict(FRI, 60), want)


def test_holiday_excluded_from_dow_mean(data, monkeypatch):
    end = data.index[FRI] - 60
    fri = next(i for i in range(end, 0, -1) if data.days[i].weekday() == 4)
    total = data.total.copy(); total[fri] = 0
    monkeypatch.setattr(splits, "HOLIDAYS", splits.HOLIDAYS | {data.days[fri]})
    a = DowMean(data, weeks=4).predict(FRI, 60)
    b = DowMean(Data(data.days, total, data.own, data.od), weeks=4).predict(FRI, 60)
    assert np.array_equal(a, b)


def test_adaptive_follows_the_level_of_the_day(data):
    own = data.own.copy(); i = data.index[FRI]
    own[i, 40:59] = own[i, 40:59] * 3
    busy = Data(data.days, data.total, own, data.od)
    assert AdaptiveDowMean(busy, 4, 50).predict(FRI, 60).sum() > AdaptiveDowMean(data, 4, 50).predict(FRI, 60).sum() * 1.2


def test_ideal_is_5_percent_of_truth(data):
    i = data.index[FRI]
    assert np.allclose(Ideal(data).predict(FRI, 60), .05 * data.total[i, 59:77])


def test_flat_mean_is_the_same_every_day(data):
    m = FlatMean(data, weeks=4)
    assert np.array_equal(m.profile(FRI, FRI), m.profile(FRI, FRI + timedelta(days=1)))


def test_shares_sum_to_one(data):
    s = dest_shares(data, FRI, FRI)
    assert s.shape == (24, 29, 29)
    assert np.allclose(s.sum(axis=2), 1)
