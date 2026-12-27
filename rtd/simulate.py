"""Prepares the simulated days and runs them in parallel in Julia."""

import subprocess
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ROOT, SEED, SHARE
from .forecasts import H, Data, dest_shares
from .splits import is_dst_day, is_ordinary

TABLES = ROOT / "data" / "tables"
FORECASTS = ROOT / "data" / "days"


def draw_days(first: date, last: date, per_weekday: int, exclude=(), per_week: int = 1) -> list[date]:
    """Random ordinary days, as many for each weekday, at most `per_week` per calendar week."""
    rng = np.random.default_rng(SEED)
    days = [first + timedelta(days=i) for i in range((last - first).days + 1)]
    ok = [d for d in days if d not in exclude and is_ordinary(d) and not any(is_dst_day(d + timedelta(days=k)) for k in (-1, 1))]
    while True:
        out, weeks = [], []
        for k in rng.permutation(np.repeat(np.arange(7), per_weekday)):
            free = [d for d in ok if d.weekday() == k and weeks.count(d.isocalendar()[:2]) < per_week and d not in out]
            if not free:
                break
            out.append(free[rng.integers(len(free))])
            weeks.append(out[-1].isocalendar()[:2])
        else:
            return sorted(out)


def export_requests(own: pd.DataFrame, day: date, path: Path) -> None:
    start = pd.Timestamp(day - timedelta(days=1))
    minute = (own.request_time - start) // pd.Timedelta(minutes=1)
    x = own.assign(minute=minute)[minute.between(0, 2 * 1440 + 10 * H - 1)]
    x = x.sort_values("minute", kind="stable")
    x[["minute", "origin", "destination", "fare"]].set_axis(["minute", "o", "d", "fare"], axis=1).to_csv(path, index=False)


def export_day(data: Data, own: pd.DataFrame, forecaster, day: date, out: Path) -> None:
    """Files read by engine/replay.jl. forecaster=None: requests only (exact forecast)."""
    out.mkdir(parents=True, exist_ok=True)
    export_requests(own, day, out / "requests.csv")
    if forecaster is None:
        return
    prev = day - timedelta(days=1)
    F = np.stack([forecaster.predict(d, s) for d in (prev, day) for s in range(1, 145)])
    F.astype("float32").tofile(out / "forecast.bin")
    S = np.stack([dest_shares(data, prev, prev + timedelta(days=k)) for k in range(3)])
    S.astype("float32").tofile(out / "shares.bin")


def export_tables(data: Data) -> None:
    """Mean requests and fares of 2025 by weekday: same terminal values and fares for every policy."""
    TABLES.mkdir(parents=True, exist_ok=True)
    od = data.od
    d = od.day.dt.date
    keep = [x for x in data.days if x.year == 2025 and is_ordinary(x)]
    od = od[d.isin(set(keep))]
    for k in range(7):
        n = sum(x.weekday() == k for x in keep)
        g = od[od.day.dt.weekday == k].groupby(["origin", "destination", "hour"])[["n", "fare_sum"]].sum().reset_index()
        pd.DataFrame({"o": g.origin, "d": g.destination, "hour": g.hour, "rate": SHARE * g.n / (6 * n),
                      "fare": g.fare_sum / g.n}).to_csv(TABLES / f"dow_{k + 1}.csv", index=False)


def pending(jobs: list[dict], out: Path) -> list[dict]:
    return [j for j in jobs if not (out / f"{j['key']}.csv").exists()]


def job_line(j: dict) -> str:
    return f"{j['key']}\t{j['dir']}\t{j['policy']}\t{j['dow']}\n"


def write_jobs(jobs: list[dict], out: Path) -> Path:
    """List of the missing jobs, one per line, for scripts/slurm_days.sh on a cluster."""
    out.mkdir(parents=True, exist_ok=True)
    f = out.with_suffix(".jobs.txt")
    f.write_text("".join(map(job_line, pending(jobs, out))))
    return f


def collect(jobs: list[dict], out: Path) -> pd.DataFrame:
    """One row per job; refuses to go on when some are missing."""
    missing = pending(jobs, out)
    if missing:
        raise RuntimeError(f"{len(missing)} unfinished simulations, first: {missing[0]['key']}")
    return pd.concat([pd.read_csv(out / f"{j['key']}.csv") for j in jobs], ignore_index=True)


def run(jobs: list[dict], out: Path, workers: int = 8) -> pd.DataFrame:
    """Runs the missing jobs and returns one row per job. Safe to stop and start again."""
    out.mkdir(parents=True, exist_ok=True)
    todo = pending(jobs, out)
    logs = ROOT / "data" / "logs"
    procs = []
    for w in range(min(workers, len(todo))):
        f = logs / f"{out.name}_worker{w}.txt"
        f.write_text("".join(map(job_line, todo[w::workers])))
        procs.append(subprocess.Popen(["julia", "--project", "scripts/run_worker.jl", str(f), str(out)],
                                      cwd=ROOT, stdout=open(f.with_suffix(".log"), "w"), stderr=subprocess.STDOUT))
    if any([p.wait() for p in procs]):
        raise RuntimeError(f"a worker failed, see {logs}")
    return collect(jobs, out)
