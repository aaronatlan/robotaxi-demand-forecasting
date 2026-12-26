from datetime import date

import numpy as np
import pandas as pd
import pytest

from rtd import data
from rtd.splits import is_dst_day, split_of


def raw_trips(n=4000):
    """A small file with the TLC columns. Zones 4 and 12 are in Manhattan, 1 is not."""
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "request_datetime": pd.Timestamp("2025-09-02") + pd.to_timedelta(rng.integers(0, 86400, n), unit="s"),
        "PULocationID": rng.choice([4, 12, 1], n),
        "DOLocationID": rng.choice([4, 12], n),
        "trip_time": 600, "trip_miles": 2.0, "base_passenger_fare": 20.0,
    })


def test_split_boundaries():
    assert split_of(date(2024, 12, 31)) == "history"
    assert split_of(date(2025, 1, 1)) == "train"
    assert split_of(date(2025, 12, 31)) == "train"
    assert split_of(date(2026, 1, 1)) == "val"
    assert split_of(date(2026, 4, 30)) == "val"
    assert split_of(date(2026, 5, 1)) == "test"


def test_dst_days():
    assert is_dst_day(date(2025, 11, 2)) and is_dst_day(date(2026, 3, 8))
    assert not is_dst_day(date(2025, 11, 3))


def test_test_months_are_locked(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "FROZEN", tmp_path / "frozen.json")
    with pytest.raises(PermissionError):
        data.fetch_month("2026-05")


def test_cleaning_matches_original_project():
    raw = raw_trips(6)
    raw["PULocationID"] = [4, 1, 4, 4, 4, 4]
    raw["trip_time"] = [600, 600, 59, 10801, 600, 600]
    raw["base_passenger_fare"] = [20, 20, 20, 20, 0, 20]
    raw["trip_miles"] = [2, 2, 2, 2, 2, 51]
    assert len(data.clean(raw)) == 1


def test_slots_and_empty_cells():
    raw = raw_trips(2)
    raw["request_datetime"] = pd.to_datetime(["2025-09-02 00:09:59", "2025-09-02 00:10:00"])
    raw["PULocationID"] = 4
    trips = data.clean(raw)
    assert list(trips.slot) == [1, 2]
    cube = data.count_cube(trips, [date(2025, 9, 2)])
    assert cube.shape == (1, 144, 29)
    assert cube.sum() == 2
    assert cube[0, 2].sum() == 0


def test_thinning_is_reproducible_and_near_5_percent():
    trips = data.clean(raw_trips(60000))
    a, b = data.thin(trips, "2025-09"), data.thin(trips, "2025-09")
    assert a.equals(b)
    assert 0.045 < len(a) / len(trips) < 0.055
    assert not data.thin(trips, "2025-10").equals(a)
