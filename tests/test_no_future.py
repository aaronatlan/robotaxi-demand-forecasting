"""A forecast made at time t must not move when everything after t changes."""

from datetime import date

import numpy as np
import pytest

from rtd.forecasts import ALL_FORECASTERS, DowMean, Ideal, dest_shares
from rtd.frozen import corrupt_future, leaks

D = date(2025, 7, 18)      # a Friday


@pytest.mark.parametrize("make", ALL_FORECASTERS)
@pytest.mark.parametrize("slot", [1, 60, 141])
def test_future_does_not_change_forecast(make, slot, data):
    before = make(data).predict(D, slot)
    after = make(corrupt_future(data, D, slot)).predict(D, slot)
    assert before.shape == (18, 29) and before.min() >= 0 and before.sum() > 0
    assert np.array_equal(before, after)


def test_corruption_is_detected(data):
    a = Ideal(data).predict(D, 60)
    assert not np.array_equal(a, Ideal(corrupt_future(data, D, 60)).predict(D, 60))


def test_destination_shares_ignore_the_future(data):
    a = dest_shares(data, D, D)
    assert np.array_equal(a, dest_shares(corrupt_future(data, D, 1), D, D))


def test_leak_check_catches_a_leak(data):
    assert leaks(data, lambda d: DowMean(d, 4), [D]) == []
    assert len(leaks(data, Ideal, [D])) == 3
