"""What anyone could know in advance about a day: calendar, weather forecast, permitted events."""

import io
import json
import subprocess
import urllib.parse
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .data import FROZEN, ROOT, SLOTS, ZONES
from .splits import HOLIDAYS, TEST_START

DIR = ROOT / "data" / "context"
WEATHER_URL = "https://previous-runs-api.open-meteo.com/v1/forecast?"
EVENTS_URL = "https://data.cityofnewyork.us/resource/bkfu-528j.csv?"

# "previous_day1" is the forecast issued one day before the hour it describes, never the observation.
WEATHER = ["temperature_2m_previous_day1", "rain_previous_day1", "snowfall_previous_day1"]

MAJOR = ["Parade", "Athletic Race / Tour"]
STREET = ["Street Festival", "Street Event", "Single Block Festival"]

# Our zones touched by each community board (64 is Central Park).
BOARD_ZONES = {1: [3, 4], 2: [4, 10, 14, 15], 3: [3, 6, 18], 4: [2, 8, 11, 17], 5: [2, 5, 8, 13, 14, 16],
               6: [7, 18, 20], 7: [12, 17, 19, 21], 8: [1, 9], 9: [19, 24], 10: [22, 27], 11: [25, 26],
               12: [23, 28, 29], 64: [21]}

# New York City public schools closed for several days (first day, last day).
SCHOOL_BREAKS = [("2024-12-24", "2025-01-01"), ("2025-02-17", "2025-02-21"), ("2025-04-14", "2025-04-18"),
                 ("2025-06-27", "2025-09-03"), ("2025-11-27", "2025-11-28"), ("2025-12-24", "2026-01-02"),
                 ("2026-02-16", "2026-02-20"), ("2026-04-02", "2026-04-10"), ("2026-06-27", "2026-09-09")]


def _get(url: str, query: dict) -> bytes:
    # curl uses the certificates of the system; Python's own store rejects the city's site on macOS
    return subprocess.run(["curl", "-sSf", "--max-time", "120", url + urllib.parse.urlencode(query)],
                          check=True, capture_output=True).stdout


def fetch(first: date, last: date) -> None:
    if last >= TEST_START and not FROZEN.exists():
        raise PermissionError("the test months stay closed until the model is frozen")
    DIR.mkdir(parents=True, exist_ok=True)
    h = json.loads(_get(WEATHER_URL, {
        "latitude": 40.77, "longitude": -73.97, "hourly": ",".join(WEATHER), "timezone": "America/New_York",
        "start_date": first, "end_date": last}))["hourly"]
    pd.DataFrame(h).to_csv(DIR / "weather.csv", index=False)
    types = ",".join(f"'{t}'" for t in MAJOR + STREET)
    raw = _get(EVENTS_URL, {
        "$select": "event_id,event_name,event_type,start_date_time,end_date_time,community_board", "$limit": 50000,
        "$order": "start_date_time,event_id",
        "$where": f"event_borough='Manhattan' AND event_type in({types}) AND end_date_time >= '{first}T00:00:00' "
                  f"AND start_date_time < '{last + timedelta(days=1)}T00:00:00'"})
    pd.read_csv(io.BytesIO(raw)).to_csv(DIR / "events.csv", index=False)


def weather_cube(w: pd.DataFrame, days: list[date]) -> np.ndarray:
    """[day, hour, (temperature, rain, snow)]. A missing hour stays NaN, which LightGBM accepts."""
    t = pd.to_datetime(w["time"])
    out = np.full((len(days), 24, 3), np.nan)
    pos = {d: i for i, d in enumerate(days)}
    for d, h, *x in zip(t.dt.date, t.dt.hour, *(w[c] for c in WEATHER)):
        if d in pos:
            out[pos[d], h] = x
    return out


def event_cube(e: pd.DataFrame, days: list[date]) -> np.ndarray:
    """[day, slot, zone, (major, street)]: permits active in each zone. Permits of more than a day are left out."""
    long = pd.to_datetime(e.end_date_time) - pd.to_datetime(e.start_date_time) > pd.Timedelta(days=1)
    e = e[~long]
    out = np.zeros((len(days) * SLOTS, ZONES, 2), dtype="int16")
    origin = pd.Timestamp(days[0])
    a = (pd.to_datetime(e.start_date_time) - origin) // pd.Timedelta(minutes=10)
    b = -((origin - pd.to_datetime(e.end_date_time)) // pd.Timedelta(minutes=10))
    for typ, boards, s, f in zip(e.event_type, e.community_board, a, b):
        if typ not in MAJOR + STREET:
            continue
        zones = {z for c in str(boards).split(",") if c.strip() for z in BOARD_ZONES.get(int(float(c)), [])}
        if zones and f > 0 and s < len(out):
            out[max(s, 0):f, [z - 1 for z in sorted(zones)], int(typ in STREET)] += 1
    return out.reshape(len(days), SLOTS, ZONES, 2)


def is_school_break(d: date) -> bool:
    return any(a <= str(d) <= b for a, b in SCHOOL_BREAKS)


class Context:
    def __init__(self, days: list[date], weather: np.ndarray, events: np.ndarray):
        self.weather, self.events = weather, events
        self.holiday = np.array([d in HOLIDAYS for d in days])
        self.near_holiday = np.array([(d - timedelta(days=1)) in HOLIDAYS or (d + timedelta(days=1)) in HOLIDAYS for d in days])
        self.school_break = np.array([is_school_break(d) for d in days])
        self.dow = np.array([d.weekday() for d in days])


def load_context(days: list[date]) -> Context:
    return Context(days, weather_cube(pd.read_csv(DIR / "weather.csv"), days),
                   event_cube(pd.read_csv(DIR / "events.csv"), days))
