"""Download and reduce the trips. Usage: python scripts/fetch_trips.py 2024-10 2026-04"""

import sys
from concurrent.futures import ThreadPoolExecutor

from rtd.data import check_unlocked, fetch_month
from rtd.splits import months


def one(m):
    fetch_month(m)
    print(m, "ok", flush=True)


if __name__ == "__main__":
    ms = months(sys.argv[1], sys.argv[2])
    for m in ms:
        check_unlocked(m)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(one, ms))
