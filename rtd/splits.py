"""Dates of every data set. The split is by date: slots of the same day are never shared."""

from datetime import date, timedelta
from zoneinfo import ZoneInfo
from datetime import datetime

HISTORY_START = date(2024, 10, 1)
TRAIN_START = date(2025, 1, 1)
VAL_START = date(2026, 1, 1)
TEST_START = date(2026, 5, 1)
TEST_END = date(2026, 10, 31)

NY = ZoneInfo("America/New_York")


def split_of(day: date) -> str:
    if not HISTORY_START <= day <= TEST_END:
        raise ValueError(f"{day} is outside the study period")
    if day < TRAIN_START:
        return "history"
    if day < VAL_START:
        return "train"
    return "val" if day < TEST_START else "test"


def is_dst_day(day: date) -> bool:
    """True when the clocks change that day (23 or 25 hours)."""
    a = datetime(day.year, day.month, day.day, tzinfo=NY)
    n = day + timedelta(days=1)
    return a.utcoffset() != datetime(n.year, n.month, n.day, tzinfo=NY).utcoffset()


def months(first: str, last: str) -> list[str]:
    y, m = map(int, first.split("-"))
    out = []
    while f"{y}-{m:02d}" <= last:
        out.append(f"{y}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


# US federal holidays of the study period: they are not used to compute an ordinary weekday.
HOLIDAYS = {date.fromisoformat(d) for d in (
    "2024-10-14 2024-11-11 2024-11-28 2024-12-25 "
    "2025-01-01 2025-01-20 2025-02-17 2025-05-26 2025-06-19 2025-07-04 2025-09-01 2025-10-13 "
    "2025-11-11 2025-11-27 2025-12-25 "
    "2026-01-01 2026-01-19 2026-02-16 2026-05-25 2026-06-19 2026-07-03 2026-07-04 2026-09-07 2026-10-12"
).split()}


def is_ordinary(day: date) -> bool:
    return day not in HOLIDAYS and not is_dst_day(day)
