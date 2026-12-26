"""Ride requests: download, cleaning, the operator's 5% share, counts.

This is the only module that knows the TLC file format. Everything after it uses the tables
described in docs/input_format.md.
"""

import calendar
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .splits import TEST_START

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "trips"
FROZEN = ROOT / "config" / "frozen.json"
URL = "https://d37ci6vzurychx.cloudfront.net/trip-data/fhvhv_tripdata_{}.parquet"

SLOTS, ZONES, SHARE, SEED = 144, 29, 0.05, 20261226
COLUMNS = ["request_datetime", "PULocationID", "DOLocationID", "trip_time", "trip_miles", "base_passenger_fare"]


def check_unlocked(month: str) -> None:
    """The test months stay closed until the model is frozen (config/frozen.json)."""
    if month >= TEST_START.strftime("%Y-%m") and not FROZEN.exists():
        raise PermissionError(f"{month} belongs to the test set, which is locked until {FROZEN.name} exists")


def zone_map() -> pd.Series:
    return pd.read_csv(ROOT / "data" / "reference" / "zone_groups.csv").set_index("zone")["group"]


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Same filters as the original project. One row per request, zones numbered 1 to 29."""
    g = zone_map()
    keep = (raw.PULocationID.isin(g.index) & raw.DOLocationID.isin(g.index)
            & raw.trip_time.between(60, 10800)
            & (raw.trip_miles > 0) & (raw.trip_miles <= 50)
            & (raw.base_passenger_fare > 0) & (raw.base_passenger_fare <= 500))
    r = raw[keep]
    t = r.request_datetime
    return pd.DataFrame({
        "request_time": t,
        "day": t.dt.normalize(),
        "slot": ((t.dt.hour * 60 + t.dt.minute) // 10 + 1).astype("int16"),
        "origin": r.PULocationID.map(g).astype("int16"),
        "destination": r.DOLocationID.map(g).astype("int16"),
        "fare": r.base_passenger_fare.astype("float32"),
    }).reset_index(drop=True)


def thin(trips: pd.DataFrame, month: str) -> pd.DataFrame:
    """The requests our operator receives: each trip independently with probability 5%."""
    y, m = map(int, month.split("-"))
    keep = np.random.default_rng([SEED, y, m]).random(len(trips)) < SHARE
    return trips[keep].sort_values("request_time", kind="stable").reset_index(drop=True)


def count_cube(trips: pd.DataFrame, days: list[date]) -> np.ndarray:
    """Requests by [day, slot, origin]; a cell without any request is 0."""
    pos = {pd.Timestamp(d): i for i, d in enumerate(days)}
    i = trips.day.map(pos)
    ok = i.notna().to_numpy()
    flat = np.ravel_multi_index(
        (i[ok].astype(int), trips.slot[ok].astype(int) - 1, trips.origin[ok].astype(int) - 1),
        (len(days), SLOTS, ZONES))
    return np.bincount(flat, minlength=len(days) * SLOTS * ZONES).reshape(len(days), SLOTS, ZONES)


def month_days(month: str) -> list[date]:
    y, m = map(int, month.split("-"))
    return [date(y, m, d) for d in range(1, calendar.monthrange(y, m)[1] + 1)]


def fetch_month(month: str) -> None:
    """Download one month, keep the reduced tables, delete the raw file."""
    check_unlocked(month)
    done = OUT / f"cube_{month}.npy"
    if done.exists():
        return
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    raw = RAW / f"{month}.parquet"
    part = raw.with_suffix(".part")
    urllib.request.urlretrieve(URL.format(month), part)
    part.rename(raw)
    trips = clean(pq.read_table(raw, columns=COLUMNS).to_pandas())
    days = month_days(month)
    trips = trips[trips.day.isin(pd.to_datetime(days))].reset_index(drop=True)
    thin(trips, month).to_parquet(OUT / f"own_{month}.parquet")
    od = (trips.assign(hour=trips.request_time.dt.hour.astype("int8"))
          .groupby(["day", "hour", "origin", "destination"])
          .agg(n=("fare", "size"), fare_sum=("fare", "sum")).reset_index())
    od.to_parquet(OUT / f"od_{month}.parquet")
    tmp = OUT / f"tmp_{month}.npy"
    np.save(tmp, count_cube(trips, days).astype("int32"))
    tmp.rename(done)          # written last: its presence means the month is complete
    raw.unlink()


def available_months() -> list[str]:
    ms = sorted(p.stem[5:] for p in OUT.glob("cube_*.npy"))
    for m in ms:
        check_unlocked(m)
    return ms


def load_total() -> tuple[list[date], np.ndarray]:
    ms = available_months()
    return [d for m in ms for d in month_days(m)], np.concatenate([np.load(OUT / f"cube_{m}.npy") for m in ms])


def load_total_od() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(OUT / f"od_{m}.parquet") for m in available_months()], ignore_index=True)


def load_own() -> pd.DataFrame:
    return pd.concat([pd.read_parquet(OUT / f"own_{m}.parquet") for m in available_months()], ignore_index=True)
