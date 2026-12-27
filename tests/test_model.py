"""The model must not see the future, and must be able to learn."""

from datetime import date, timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest

from rtd import context as cx
from rtd.evaluate import poisson_deviance
from rtd.features import NAMES, Features
from rtd.forecasts import DowMean
from rtd.models import GBDTForecaster, columns, dataset, predict_total, rows
from rtd.frozen import corrupt_future
from test_no_future import D


@pytest.fixture(scope="module")
def ctx(data):
    rng = np.random.default_rng(3)
    n = len(data.days)
    return cx.Context(data.days, rng.normal(10, 5, (n, 24, 3)), rng.integers(0, 2, (n, 144, 29, 2)))


@pytest.fixture(scope="module")
def fitted(data, ctx):
    days = data.days[100:120]
    r = rows(Features(data, ctx), days, set(days), per_slot=2)
    p = {"objective": "poisson", "num_leaves": 63, "min_data_in_leaf": 20, "learning_rate": .2, "verbose": -1}
    return r, lgb.train(p, dataset(*r[:3], columns()), 60)


@pytest.mark.parametrize("start", ["dow", "adaptive"])
@pytest.mark.parametrize("slot", [1, 60, 141])
def test_future_does_not_change_model(slot, start, data, ctx, fitted):
    a = GBDTForecaster(data, ctx, fitted[1], start).predict(D, slot)
    b = GBDTForecaster(corrupt_future(data, D, slot), ctx, fitted[1], start).predict(D, slot)
    assert a.shape == (18, 29) and a.min() > 0
    assert np.array_equal(a, b)


@pytest.mark.parametrize("slot", [1, 60, 144])
def test_no_feature_moves_with_the_future(slot, data, ctx):
    a, _ = Features(data, ctx).build(D, [slot])
    b, _ = Features(corrupt_future(data, D, slot), ctx).build(D, [slot])
    moved = [n for k, n in enumerate(NAMES) if not np.array_equal(a[..., k], b[..., k])]
    assert moved == []


def test_features_do_react_to_the_past(data, ctx):
    a, _ = Features(data, ctx).build(D, [60])
    b, _ = Features(corrupt_future(data, D, 50), ctx).build(D, [60])
    assert not np.array_equal(a[..., NAMES.index("city_3h")], b[..., NAMES.index("city_3h")])


def test_batch_and_single_slot_agree(data, ctx):
    f = Features(data, ctx)
    assert np.array_equal(f.build(D, np.arange(1, 145))[0][59], f.build(D, [60])[0][0])


def test_rows_never_target_a_day_outside_the_split(data, ctx):
    days = data.days[100:103]
    X, y, base, when = rows(Features(data, ctx), days, set(days))
    last = when == data.index[days[-1]]
    assert last.sum() < (when == data.index[days[0]]).sum()
    assert (X[last, NAMES.index("slot")] - X[last, NAMES.index("horizon")]).min() >= 0      # never past midnight


def test_labels_match_the_target_slot(data, ctx):
    days = [D, D + timedelta(days=1)]
    X, y, base, when = rows(Features(data, ctx), [D], set(days), slots=[141])
    y = y.reshape(18, 29)
    i = data.index[D]
    assert np.array_equal(y[3], data.total[i, 143]) and np.array_equal(y[4], data.total[i + 1, 0])
    assert (X.reshape(18, 29, -1)[4:, :, NAMES.index("dow")] == 5).all()                    # Saturday


def test_model_can_learn(fitted, data):
    (X, y, base, _), b = fitted
    assert poisson_deviance(y, predict_total(b, X, base)) < .9 * poisson_deviance(y, base)


def test_weather_is_a_forecast():
    assert all(c.endswith("_previous_day1") for c in cx.WEATHER)


def test_test_period_is_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(cx, "FROZEN", tmp_path / "missing.json")
    with pytest.raises(PermissionError):
        cx.fetch(date(2026, 4, 1), date(2026, 5, 1))


def test_events_are_placed_in_time_and_space():
    e = pd.DataFrame({"event_type": ["Parade", "Sport - Youth", "Street Event"], "community_board": ["5,", "5,", "1, 64,"],
                      "start_date_time": ["2025-06-14T12:00:00"] * 2 + ["2025-06-01T00:00:00"],
                      "end_date_time": ["2025-06-14T13:00:00"] * 2 + ["2025-06-30T00:00:00"]})
    x = cx.event_cube(e, [date(2025, 6, 14)])
    assert x[0, 72:78, 12, 0].tolist() == [1] * 6 and x[0, 71, 12, 0] == x[0, 78, 12, 0] == 0
    assert x[..., 1].sum() == 0 and x[0, 72, 0, 0] == 0          # too long is dropped, other zones untouched


def test_weather_local_hours():
    w = pd.DataFrame({"time": ["2025-06-14T00:00", "2025-06-14T05:00"], **{c: [1., 2.] for c in cx.WEATHER}})
    x = cx.weather_cube(w, [date(2025, 6, 14)])
    assert x[0, 0, 0] == 1 and x[0, 5, 0] == 2 and np.isnan(x[0, 1, 0])
