"""Round 7: consent-gated individual posture records."""
import csv
from pathlib import Path

import numpy as np
import pytest

from ceapp.individual import IndividualConfigError, load_individual


class P:
    def __init__(self, x, y, head_up, facing, width=50, cam=0):
        self.center = np.array([x, y], float)
        self.head_up, self.facing_front, self.shoulder_width, self.cam = head_up, facing, width, cam
        self.is_teacher, self.excluded = False, False


def _setup(tmp: Path):
    with open(tmp / "consent.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["roll_number", "seat_id", "consented", "consent_date"])
        w.writerow(["23B0001", "A1", "yes", "2026-12-14"]); w.writerow(["23B0002", "A2", "no", "2026-12-14"])
    with open(tmp / "seats.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["seat_id", "cam", "x0", "y0", "x1", "y1"])
        w.writerow(["A1", 0, 0, 0, 100, 100]); w.writerow(["A2", 0, 100, 0, 200, 100])
    return {"individual": {"enabled": True, "ethics_approval_ref": "TEST-1", "consent_csv": "consent.csv",
                           "seat_map_csv": "seats.csv", "long_head_down_s": 60}}


def test_off_by_default_and_refuses_without_safeguards(tmp_path):
    assert load_individual({}, tmp_path) is None
    with pytest.raises(IndividualConfigError, match="ethics_approval_ref"):
        load_individual({"individual": {"enabled": True}}, tmp_path)


def test_only_consenting_students_are_recorded(tmp_path):
    rec = load_individual(_setup(tmp_path), tmp_path)
    for i in range(240):                                    # 2 minutes at 2 fps
        rec.update(i * 0.5, [P(50, 50, True, True), P(150, 50, True, True)])
    rows = rec.rows()
    assert [r["roll_number"] for r in rows] == ["23B0001"]   # 23B0002 did not consent: nothing kept
    assert rows[0]["pct_head_toward_front"] == 100.0 and rows[0]["reliability"] == "good"


def test_long_head_down_episode_and_small_people(tmp_path):
    rec = load_individual(_setup(tmp_path), tmp_path)
    t = 0.0
    for _ in range(300):                                    # 150 s head down -> one episode (>= 60 s)
        rec.update(t, [P(50, 50, False, False)]); t += 0.5
    for _ in range(100):
        rec.update(t, [P(50, 50, True, True)]); t += 0.5
    r = rec.rows()[0]
    assert r["long_head_down_episodes"] == 1 and r["longest_head_down_min"] >= 2.4
    rec2 = load_individual(_setup(tmp_path), tmp_path)
    for i in range(300):
        rec2.update(i * 0.5, [P(50, 50, True, True, width=10)])   # too small: not measurable
    r2 = rec2.rows()[0]
    assert r2["pct_head_toward_front"] is None and r2["reliability"] == "low"


def test_written_file_is_owner_only_and_labelled(tmp_path):
    rec = load_individual(_setup(tmp_path), tmp_path)
    for i in range(200):
        rec.update(i * 0.5, [P(50, 50, True, True)])
    path = rec.write(tmp_path / "out", 7)
    assert oct(path.stat().st_mode)[-3:] == "600"
    head = path.read_text().splitlines()[0]
    assert "NOT focus or attention" in head and "TEST-1" in head
