"""2-3 cameras without calibration: students cannot be matched across cameras, so the session must not
add the cameras' people together (that counted a student seen by two cameras twice). Found in a
2-camera run_class session on Jan 2: both cameras saw the same 9 stand-in people and the class count was 18."""
from pathlib import Path

import numpy as np

from ceapp import classrun, readiness, storage
from ceapp import session_summary as ssum
from ceapp.config import load_config
from ceapp.pipeline import SessionProcessor, camera_specs, fusion_mode, main_camera

OFFS = np.array([[0, -1], [-.2, -1.1], [.2, -1.1], [-.4, -1], [.4, -1], [-1, 0], [1, 0], [-1.2, 1], [1.2, 1],
                 [-1.3, 2], [1.3, 2], [-.6, 2], [.6, 2], [-.6, 3], [.6, 3], [-.6, 4], [.6, 4]])
CAL = {"image": [[0, 0], [1280, 0], [1280, 720], [0, 720]], "room": [[0, 0], [8, 0], [8, 6], [0, 6]]}


def _people(n, seed=0):
    rng = np.random.default_rng(seed)
    kps = np.array([np.array([150 + 120 * i, 300 + rng.uniform(-20, 20)]) + 25 * OFFS for i in range(n)])
    return kps, np.full((n, 17), 0.9)


def _proc(cams):
    cfg = load_config(overrides={"cameras": cams, "privacy": {"retention_days": None}})
    con = storage.connect(Path(":memory:"))
    sid = storage.start_session(con, "t", "stream", "m", "cpu", {})
    return SessionProcessor(cfg, con, sid, camera_specs(cfg))


def test_two_uncalibrated_cameras_use_the_front_camera_not_the_sum():
    proc = _proc([{"input": "0", "role": "front"}, {"input": "1", "role": "aux"}])
    people, _ = proc.build_people([_people(8), _people(6, seed=1)], [(720, 1280), (720, 1280)])
    assert proc._view_counts == [8, 6]
    assert len(people) == 8 and all(p.cam == 0 for p in people)      # was 14: 8 + 6


def test_front_role_picks_the_camera_even_when_it_is_listed_second():
    specs = [{"role": "aux", "h": None}, {"role": "front", "h": None}]
    assert main_camera(specs) == 1
    proc = _proc([{"input": "0", "role": "aux"}, {"input": "1", "role": "front"}])
    people, _ = proc.build_people([_people(8), _people(6, seed=1)], [(720, 1280), (720, 1280)])
    assert len(people) == 6 and all(p.cam == 1 for p in people)


def test_calibrated_cameras_are_still_fused():
    proc = _proc([{"input": "0", "role": "front", "room_points": CAL},
                  {"input": "1", "role": "aux", "room_points": CAL}])
    same = _people(8)
    people, _ = proc.build_people([same, same], [(720, 1280), (720, 1280)])
    assert len(people) == 8                                           # matched, not 16


def test_fusion_mode():
    assert fusion_mode([{"h": None}]) == "single"
    assert fusion_mode([{"h": None}, {"h": np.eye(3)}]) == "front_camera_only"
    assert fusion_mode([{"h": np.eye(3)}, {"h": np.eye(3)}]) == "calibrated"


def test_check_warns_but_does_not_block():
    cfg = load_config(overrides={"cameras": [{"input": "0"}, {"input": "1"}]})
    c = readiness.check_calibration(cfg)
    assert c is not None and c.status == "WARN" and not c.fatal
    assert "camera 1, 2 are not calibrated" in c.detail and "front camera only" in c.detail
    assert "calibrate_camera.py" in c.fix
    cfg = load_config(overrides={"cameras": [{"input": "0", "room_points": CAL}, {"input": "1"}]})
    assert "camera 2 is not calibrated" in readiness.check_calibration(cfg).detail
    assert readiness.check_calibration(load_config(overrides={"cameras": []})) is None
    cfg = load_config(overrides={"cameras": [{"input": "0", "room_points": CAL}, {"input": "1", "room_points": CAL}]})
    assert readiness.check_calibration(cfg) is None


def test_run_class_two_webcams_shows_the_warning_and_can_start(monkeypatch, tmp_path, capsys):
    from tests.test_run_class import FakeCap, _ready_env
    base = _ready_env(monkeypatch, tmp_path)
    rc = classrun.main(base + ["--check-only", "--camera", "0", "--camera", "1"], opener=lambda s: FakeCap(),
                       runner=lambda *a, **k: None)
    out = capsys.readouterr().out
    assert rc == 0 and "[WARN] Camera fusion" in out and "front camera only" in out


def test_summary_coverage_is_not_measured_without_calibration(tmp_path):
    con = storage.connect(tmp_path / "s.db")
    sid = storage.start_session(con, "Week 2", "stream", "m", "cpu",
                                {"cameras": 2, "camera_fusion": "front_camera_only"})
    for m in range(3):
        storage.save_minute(con, sid, m, {"class": {"people_mean": 20.0, "people_best_camera": 20.0, "cameras": 2}})
    storage.end_session(con, sid, "completed")
    cov = ssum.summarise(con, [sid], scan_roots=[tmp_path / "scan"])["sessions"][0]["measures"]["coverage"]
    assert cov["verdict"] == "NOT MEASURED" and "not calibrated" in cov["result"]
    con.close()


def test_calibrated_fusion_prefers_the_front_camera_wherever_it_is_listed():
    """Fusion used to prefer camera 0 even when camera 0 was the side ('aux') camera, so every fused student
    came from the side view and 'facing the front' was unknown for the whole class."""
    proc = _proc([{"input": "0", "role": "aux", "room_points": CAL},
                  {"input": "1", "role": "front", "room_points": CAL}])
    same = _people(8)
    people, _ = proc.build_people([same, same], [(720, 1280), (720, 1280)])
    assert proc.main_cam == 1 and len(people) == 8
    assert all(p.cam == 1 for p in people) and all(p.facing_front is not None for p in people)
