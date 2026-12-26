from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from rtd.forecasts import Data


@pytest.fixture(scope="session")
def data():
    """140 synthetic days; the level depends on the weekday and on random daily shocks."""
    rng = np.random.default_rng(1)
    days = [date(2025, 3, 10) + timedelta(days=i) for i in range(140)]
    level = np.array([[4, 5, 6, 7, 8, 12, 3][d.weekday()] for d in days]) * rng.uniform(.8, 1.2, 140)
    total = rng.poisson(level[:, None, None] * np.linspace(.5, 2, 29), (140, 144, 29))
    own = rng.binomial(total, .05)
    od = pd.DataFrame([(pd.Timestamp(d), h, o, k, int(rng.integers(1, 9)), 20.0)
                       for d in days for h in (0, 12) for o in range(1, 30) for k in (1, 2, 3)],
                      columns=["day", "hour", "origin", "destination", "n", "fare_sum"])
    return Data(days, total, own, od)
