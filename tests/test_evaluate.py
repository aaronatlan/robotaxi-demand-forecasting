import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from rtd.evaluate import drop_most_influential, paired, poisson_deviance
from rtd.simulate import draw_days, export_day, pending
from rtd.forecasts import DowMean


@pytest.fixture
def runs():
    return pd.DataFrame({"day": ["a", "b", "c", "d"] * 2, "policy": ["x"] * 4 + ["y"] * 4,
                         "profit": [12., 14, 13, 30, 10, 10, 10, 10]})


def test_paired_by_hand(runs):
    r = paired(runs, "x", "y")                       # differences 2, 4, 3, 20
    assert r.mean == 7.25
    assert np.isclose(r.se, np.std([2, 4, 3, 20], ddof=1) / 2)
    assert np.isclose(r.high - r.mean, 3.182446 * r.se)      # Student, 3 degrees of freedom


def test_paired_refuses_missing_or_double_days(runs):
    with pytest.raises(ValueError):
        paired(runs.iloc[:-1], "x", "y")
    with pytest.raises(ValueError):
        paired(pd.concat([runs, runs.iloc[:1]]), "x", "y")


def test_drop_most_influential(runs):
    assert drop_most_influential(runs, "x", "y") == ("d", 3.0)


def test_poisson_deviance():
    assert poisson_deviance(np.array([2., 0]), np.array([2., 0.5])) == 0.5
    assert poisson_deviance(np.array([0.]), np.array([0.])) == 0


def test_days_are_spread_and_reproducible():
    a = draw_days(date(2026, 1, 2), date(2026, 4, 29), per_weekday=2)
    assert a == draw_days(date(2026, 1, 2), date(2026, 4, 29), per_weekday=2)
    assert len(set(a)) == 14 and [sum(d.weekday() == k for d in a) for k in range(7)] == [2] * 7
    assert len({d.isocalendar()[:2] for d in a}) == 14
    assert date(2026, 3, 8) not in a and date(2026, 3, 9) not in a       # clock change, also as warm-up


def test_finished_jobs_are_not_run_again(tmp_path):
    jobs = [{"key": "a"}, {"key": "b"}]
    (tmp_path / "a.csv").write_text("done")
    (tmp_path / "b.csv.part").write_text("interrupted")
    assert [j["key"] for j in pending(jobs, tmp_path)] == ["b"]


def test_export_layout(data, tmp_path):
    day = date(2025, 7, 18)
    own = pd.DataFrame({"request_time": pd.to_datetime(["2025-07-17 23:59:30", "2025-07-18 00:00:00", "2025-07-19 02:59:00", "2025-07-19 03:00:00"]),
                        "origin": 1, "destination": 2, "fare": 20.0})
    m = DowMean(data, 4)
    export_day(data, own, m, day, tmp_path)
    assert list(pd.read_csv(tmp_path / "requests.csv").minute) == [1439, 1440, 3059]
    F = np.fromfile(tmp_path / "forecast.bin", "float32").reshape(288, 18, 29)
    assert np.allclose(F[144 + 59], m.predict(day, 60))
    S = np.fromfile(tmp_path / "shares.bin", "float32").reshape(3, 24, 29, 29)
    assert np.allclose(S.sum(axis=3), 1)


def test_collect_refuses_missing_simulations(tmp_path):
    from rtd.simulate import collect, write_jobs
    jobs = [{"key": k, "dir": "x", "policy": "dow", "dow": 1} for k in "ab"]
    out = tmp_path / "runs"; out.mkdir()
    (out / "a.csv").write_text("day,policy,profit\n1,dow,5\n")
    assert write_jobs(jobs, out).read_text() == "b\tx\tdow\t1\n"
    with pytest.raises(RuntimeError):
        collect(jobs, out)
