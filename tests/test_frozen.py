import json
from datetime import date

from rtd.data import ROOT
from rtd.frozen import changed, fingerprints
from rtd.simulate import draw_days


def test_one_byte_or_one_file_more_is_detected(tmp_path):
    (tmp_path / "a.txt").write_text("model")
    saved = fingerprints(tmp_path, ["*.txt"])
    assert changed(saved, tmp_path, ["*.txt"]) == []
    (tmp_path / "a.txt").write_text("Model")
    (tmp_path / "b.txt").write_text("")
    assert changed(saved, tmp_path, ["*.txt"]) == ["a.txt", "b.txt"]


def test_28_test_days():
    a = draw_days(date(2026, 5, 1), date(2026, 10, 30), 4, per_week=2)
    weeks = [d.isocalendar()[:2] for d in a]
    assert len(set(a)) == 28 and [sum(d.weekday() == k for d in a) for k in range(7)] == [4] * 7
    assert max(map(weeks.count, weeks)) <= 2


def test_earlier_draws_did_not_move():
    saved = json.loads((ROOT / "config" / "val_days.json").read_text())
    first = [date.fromisoformat(d) for d in saved]
    again = json.loads((ROOT / "config" / "val_days_2.json").read_text())
    assert again == [str(d) for d in draw_days(date(2026, 1, 2), date(2026, 4, 28), 2, first)]
