"""What is frozen before the test period is opened, and the check that nothing moved since."""

import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np

from .data import FROZEN, ROOT
from .forecasts import DELAY, Data

TAG = "frozen-before-test"
PATTERNS = ["config/model_final.txt", "config/test_days.json", "config/gbdt.json", "rtd/*.py", "engine/*.jl",
            "scripts/run_worker.jl", "scripts/open_test_period.py", "data/reference/*.csv", "data/tables/dow_*.csv",
            "data/tables/V_signed_*.jls"]


def fingerprints(root: Path = ROOT, patterns=PATTERNS) -> dict[str, str]:
    files = sorted(f for p in patterns for f in root.glob(p))
    return {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def changed(saved: dict[str, str], root: Path = ROOT, patterns=PATTERNS) -> list[str]:
    now = fingerprints(root, patterns)
    return sorted(f for f in saved.keys() | now.keys() if saved.get(f) != now.get(f))


def verify() -> dict:
    """Stops if a frozen file changed, or if the freeze itself is not the one that was committed."""
    frozen = json.loads(FROZEN.read_text())
    if moved := changed(frozen["sha256"]):
        raise RuntimeError(f"changed since the freeze: {moved}")
    committed = subprocess.run(["git", "show", f"{TAG}:config/frozen.json"], cwd=ROOT, check=True, capture_output=True, text=True).stdout
    if committed != FROZEN.read_text():
        raise RuntimeError(f"frozen.json is not the one of the tag {TAG}")
    return frozen


def corrupt_future(data: Data, day, slot) -> Data:
    """Same data with everything unknown at the start of `slot` on `day` replaced by wrong values."""
    i = data.index[day]
    total, own, od = data.total.copy(), data.own.copy(), data.od.copy()
    total[i - DELAY + 1:] = total[i - DELAY + 1:] * 3 + 7      # published totals stop 60 days before
    own[i, slot - 1:] = own[i, slot - 1:] * 3 + 7              # own requests stop before the current slot
    own[i + 1:] = own[i + 1:] * 3 + 7
    late = (od.day.dt.date > data.days[i - DELAY]).to_numpy()
    od.loc[late, "n"] = od.loc[late, "n"] * od.loc[late, "destination"] + 5
    return Data(data.days, total, own, od)


def leaks(data: Data, make, days, slots=(1, 60, 141)) -> list[tuple]:
    """Decisions whose forecast moves when the future changes: must be empty."""
    honest = make(data)
    return [(d, s) for d in days for s in slots
            if not np.array_equal(honest.predict(d, s), make(corrupt_future(data, d, s)).predict(d, s))]
