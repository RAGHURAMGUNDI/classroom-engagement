"""Privacy checks: no images written, network blocked, no per-person data stored."""

import os
import socket
import sqlite3
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from ceapp import privacy
from ceapp.aggregate import MinuteAggregator
from ceapp.config import PROJECT_ROOT, load_config
from ceapp.pipeline import run, synthetic_source

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".mp4", ".avi", ".mov", ".mkv", ".webp", ".npy"}


def _media_files(root: Path):
    out = set()
    for dp, dns, fns in os.walk(root):
        dns[:] = [d for d in dns if d not in {".git", ".venv", "node_modules", "__pycache__"}]
        for f in fns:
            if Path(f).suffix.lower() in IMAGE_EXT:
                out.add(os.path.join(dp, f))
    return out


def _make_video(path: Path, seconds=6, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(seconds * fps):
        w.write(np.full((240, 320, 3), i % 255, dtype=np.uint8))
    w.release()


@pytest.fixture(autouse=True)
def _guard_off_after():
    yield
    privacy.disable()


def test_no_images_or_video_written(tmp_path):
    video = tmp_path / "input.mp4"
    _make_video(video)
    before_project = _media_files(PROJECT_ROOT)
    before_tmp = _media_files(tmp_path)
    cfg = load_config(overrides={
        "model": {"backend": "synthetic"},
        "source": {"input": str(video), "label": "privacy test", "process_fps": 5},
        "storage": {"database": str(tmp_path / "test.db")},
    })
    started = time.time()
    run(cfg, quiet=True)  # reads the real video file through OpenCV
    assert _media_files(PROJECT_ROOT) == before_project
    assert _media_files(tmp_path) == before_tmp  # only the input video, nothing new
    new_files = [p for p in tmp_path.iterdir() if p.stat().st_mtime >= started]
    assert {p.name for p in new_files} <= {"test.db", "test.db-journal"}


def test_network_is_blocked():
    privacy.enable()
    with pytest.raises(privacy.NetworkBlockedError):
        socket.create_connection(("8.8.8.8", 53), timeout=1)
    s = socket.socket()
    with pytest.raises(privacy.NetworkBlockedError):
        s.connect(("1.1.1.1", 443))
    s.close()


def test_localhost_still_allowed():
    privacy.enable()
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    c = socket.socket()
    c.connect(srv.getsockname())  # must not raise
    c.close()
    srv.close()


def test_database_has_no_per_person_data(tmp_path):
    cfg = load_config(overrides={"model": {"backend": "synthetic"},
                                 "storage": {"database": str(tmp_path / "d.db")}})
    run(cfg, frames=synthetic_source(2), source_kind="simulated", quiet=True)  # default simulator
    con = sqlite3.connect(tmp_path / "d.db")
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    allowed = {"sessions", "minutes", "zone_minutes", "response_events", "change_points", "spatial_windows",
               "spatial_cells", "event_log", "baseline_contrib", "sqlite_sequence",
               # Teaching Strategy Analytics: class/zone-level summaries, activity timeline
               "activity_segments", "strategy_responses", "response_curves", "activity_comparisons"}
    assert tables <= allowed, tables - allowed
    cols = {r[1] for t in tables - {"sqlite_sequence"} for r in con.execute(f"PRAGMA table_info({t})")}
    for bad in ("tid", "track", "person", "keypoint", "x", "y", "face", "image", "name", "identity"):
        assert not any(bad == c or c.startswith(bad + "_") for c in cols), bad
    n = con.execute("SELECT COUNT(*) FROM minutes").fetchone()[0]
    assert n == 2  # one row per minute, not per person
    # spatial cells are only stored for groups of at least min_group_size people
    small = con.execute("SELECT COUNT(*) FROM spatial_cells WHERE people_mean < ?",
                        (cfg["privacy"]["min_group_size"],)).fetchone()[0]
    assert small == 0


def test_small_groups_are_hidden():
    cfg = load_config()
    agg = MinuteAggregator(cfg)
    state = {"tid": 0, "zone": "front", "facing_front": True, "head_up": True, "looking_down": False,
             "upright": None, "p_head_up": 0.9, "p_facing": 0.9, "p_looking_down": 0.1, "movement": 0.1,
             "hand_onset": 0, "head_changed": False, "conf": 0.9, "missing": 0.0}
    for t in range(60):
        agg.add_frame(float(t), [dict(state, tid=i) for i in range(3)], 5.0)  # only 3 people
    res = agg.flush()["class"]
    assert res["insufficient"] == 1
    assert res["facing_front_pct"] is None and res["hand_raises"] is None
