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


def test_time_varying_seats_late_arrival_and_leaver():
    seats = [{"seat_id": "a", "x": 1.0, "y": 2.0, "blocked": False, "from": None, "to": None},
             {"seat_id": "late", "x": 3.0, "y": 8.0, "blocked": False, "from": 10.0, "to": None},
             {"seat_id": "leaver", "x": 5.0, "y": 5.0, "blocked": False, "from": None, "to": 10.0}]
    frames = {0.0: [(1.0, 2.0), (5.0, 5.0)], 20.0: [(1.0, 2.0), (3.0, 8.0)]}
    r = se.score_source(frames, seats)
    assert r["recall"] == 1.0 and r["count_bias"] == 0.0 and r["spurious_per_100"] == 0.0
    frames_bad = {0.0: [(1.0, 2.0), (5.0, 5.0)], 20.0: [(1.0, 2.0), (5.0, 5.0)]}   # leaver still "seen"
    r2 = se.score_source(frames_bad, seats)
    assert r2["spurious_per_100"] > 0 and r2["recall"] < 1.0


def test_coverage_finds_blind_spots():
    h = np.diag([0.01, 0.01, 1.0])                 # image px -> room m (1 px = 1 cm)
    seats = [{"seat_id": "in", "x": 5.0, "y": 5.0}, {"seat_id": "out", "x": 30.0, "y": 5.0}]
    cov = se.coverage(seats, [h, h], [(1920, 1080), (1920, 1080)])
    assert cov["in"] == [0, 1] and cov["out"] == []


def test_live_run_loop_on_two_video_files(tmp_path, monkeypatch):
    """The live path end to end on two tiny local video files, with a stand-in pose model
    (real checkpoints are exercised in CI's real-models job). Checks logging, live view and scoring."""
    import cv2
    import types
    import yaml
    sys.path.insert(0, str(ROOT))
    import staged_multicam_test as smt
    vids = []
    for i in range(2):
        p = tmp_path / f"cam{i}.mp4"
        w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
        for _ in range(40):
            w.write(np.zeros((240, 320, 3), np.uint8))
        w.release()
        vids.append(str(p))
    cal = {"image": [[0, 240], [320, 240], [320, 0], [0, 0], [160, 120]],
           "room": [[0, 0], [8, 0], [8, 10], [0, 10], [4, 5]]}
    cfg = yaml.safe_load(open(ROOT / "config.yaml"))
    cfg["cameras"] = [{"input": v, "role": "front" if i == 0 else "aux", "room_points": cal} for i, v in enumerate(vids)]
    cfgp = tmp_path / "cfg.yaml"
    cfgp.write_text(yaml.safe_dump(cfg))
    seats = tmp_path / "seats.csv"
    seats.write_text("seat_id,x_m,y_m,occupied,blocked,from_s,to_s\na,4,5,1,0,,\n")

    class FakePose:
        name, device = "fake", "cpu"

        def __call__(self, frame, **kw):
            k = np.zeros((1, 17, 2)); s = np.full((1, 17), 0.9)
            k[0, :, 0], k[0, :, 1] = 160, 100          # one person near the room centre
            k[0, 5], k[0, 6] = (140, 110), (180, 110)  # shoulders
            k[0, 0] = (160, 80)
            return k, s
    monkeypatch.setattr(smt, "build_pose", lambda *a, **k: FakePose())
    monkeypatch.setattr(smt, "OUT", tmp_path / "out")
    a = types.SimpleNamespace(scenario="T", seconds=3, fps=2.0, config=str(cfgp), confirm_consent=True,
                              seats=str(seats), print_every=1.0)
    smt.cmd_run(a)
    assert (tmp_path / "out" / "T_points.csv").exists()
    assert (tmp_path / "out" / "T_points.score.json").exists()
