"""Staged multi-camera test: scoring rules, calibration report, and a short simulated dry run."""
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

from ceapp.research import staged_eval as se

ROOT = Path(__file__).resolve().parents[1]
SEATS = [{"seat_id": "a", "x": 1.0, "y": 2.0, "blocked": False},
         {"seat_id": "b", "x": 1.0, "y": 3.0, "blocked": True},
         {"seat_id": "c", "x": 3.0, "y": 8.0, "blocked": False}]


def test_scoring_counts_hits_duplicates_and_spurious():
    frames = {0.0: [(1.05, 2.0), (1.0, 3.1), (1.1, 3.0), (6.0, 6.0)]}   # a, b, b again, nowhere
    r = se.score_source(frames, SEATS, match_radius_m=0.6)
    assert r["recall"] == round(2 / 3, 3)
    assert r["recall_blocked"] == 1.0 and r["recall_back"] == 0.0
    assert r["duplicates_per_100"] == round(100 / 3, 2) and r["spurious_per_100"] == round(100 / 3, 2)
    assert r["count_bias"] == 1.0


def test_fusion_verdict_against_front_camera():
    pts = {"cam0": {0.0: [(1.0, 2.0)]}, "cam1": {0.0: [(1.0, 3.0), (3.0, 8.0)]},
           "fused": {0.0: [(1.0, 2.0), (1.0, 3.0), (3.0, 8.0)]}}
    res = se.compare(pts, SEATS)
    assert res["best_single"]["source"] == "cam1"
    v = se.verdict(res)
    assert v["coverage_gain_ok"] and v["duplicates_ok"] and v["count_ok"] and v["not_worse_than_best_single"]


def test_empty_frames_are_counted(tmp_path):
    p = tmp_path / "pts.csv"
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["t_s", "source", "x_m", "y_m"])
        w.writerow([0, "cam0", 1.0, 2.0]); w.writerow([0.5, "cam0", "", ""])
    r = se.score_source(se.load_points(p)["cam0"], SEATS)
    assert r["frames"] == 2 and r["recall"] == round(1 / 6, 3)


def test_calibration_report_flags_bad_marks():
    sys.path.insert(0, str(ROOT))
    from calibrate_camera import report
    rng = np.random.default_rng(0)
    room = [(x, y) for x in (1, 4, 7) for y in (2, 6)]
    img = [(100 * x + 50, 700 - 60 * y) for x, y in room]
    assert "OK for fusion" in report(img, room)
    bad = [(u + rng.normal(0, 40), v + rng.normal(0, 40)) for u, v in img]
    assert "OK for fusion" not in report(bad, room)


def test_simulated_dry_run_writes_points_and_summary():
    out = subprocess.run([sys.executable, str(ROOT / "staged_multicam_test.py"), "simulate", "--seconds", "6"],
                         capture_output=True, text=True, cwd=ROOT, timeout=600)
    assert out.returncode == 0, out.stderr
    assert "SIMULATED" in out.stdout and (ROOT / "outputs" / "staged" / "SIM_summary.json").exists()


def test_live_run_refuses_without_consent_flag():
    out = subprocess.run([sys.executable, str(ROOT / "staged_multicam_test.py"), "run", "--scenario", "x"],
                         capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert out.returncode != 0 and "consent" in (out.stderr + out.stdout)
