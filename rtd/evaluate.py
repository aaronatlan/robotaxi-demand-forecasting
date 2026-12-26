"""Comparison of two policies on the same days."""

from collections import namedtuple

import numpy as np
import pandas as pd
from scipy import stats

Paired = namedtuple("Paired", "mean se low high n")


def differences(df: pd.DataFrame, a: str, b: str, value: str = "profit") -> pd.Series:
    x = df[df.policy.isin([a, b])]
    if x.duplicated(["day", "policy"]).any():
        raise ValueError("a day appears twice for the same policy")
    w = x.pivot(index="day", columns="policy", values=value)
    if w.isna().any().any() or not {a, b} <= set(w.columns):
        raise ValueError("the two policies were not run on the same days")
    return w[a] - w[b]


def paired(df, a, b, value="profit") -> Paired:
    """Mean of a - b, standard error over days, 95% Student interval."""
    d = differences(df, a, b, value)
    se = d.std(ddof=1) / np.sqrt(len(d))
    t = stats.t.ppf(.975, len(d) - 1)
    return Paired(d.mean(), se, d.mean() - t * se, d.mean() + t * se, len(d))


def drop_most_influential(df, a, b, value="profit"):
    """The day whose removal moves the mean most, and the mean without it."""
    d = differences(df, a, b, value)
    day = (d - d.mean()).abs().idxmax()
    return day, d.drop(day).mean()


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean Poisson deviance; a zero forecast is only free when nothing happens."""
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-9)
    log = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0)
    dev = 2 * (log - y + mu).mean()
    return 0.0 if abs(dev) < 1e-8 else dev
