"""How a session ended is stored (completed, stopped with Ctrl+C, camera lost, error), so the
summary can tell a clean stop from a crash; the minutes recorded so far are always kept."""
import json
import sqlite3

import numpy as np
import pytest

from ceapp import privacy, storage
from ceapp.config import load_config
from ceapp.pipeline import CameraLost, run
from ceapp.simulate import demo_setup


def _cfg(tmp_path, minutes=None):
    over, sim = demo_setup(1, 1, 3)
    over["storage"] = {"database": str(tmp_path / "d.db")}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None)
    over["source"] = dict(over.get("source", {}), max_minutes=minutes)
    return load_config(overrides=over), sim


def _frames(seconds, fps=4.0, then=None):
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(int(seconds * fps)):
        yield i / fps, [frame]
    if then is not None:
        raise then


def _session(tmp_path, sid):
    con = sqlite3.connect(tmp_path / "d.db")
    row = con.execute("SELECT ended_at, end_reason, settings_json FROM sessions WHERE id=?", (sid,)).fetchone()
    n = con.execute("SELECT COUNT(*) FROM minutes WHERE session_id=?", (sid,)).fetchone()[0]
    con.close()
    return row, n


def _run(cfg, sim, frames):
    try:
        return run(cfg, frames=frames, source_kind="file", quiet=True, sim=sim)
    finally:
        privacy.disable()


def test_completed_session(tmp_path):
    cfg, sim = _cfg(tmp_path, minutes=1)
    sid = _run(cfg, sim, _frames(70))
    (ended, reason, settings), n = _session(tmp_path, sid)
    assert ended is not None and reason == "completed" and n >= 1
    checks = json.loads(settings)["privacy_checks"]
    assert set(checks) == {"audit_connections", "block_network", "require_offline"}


def test_ctrl_c_saves_and_is_a_clean_stop(tmp_path):
    cfg, sim = _cfg(tmp_path)
    sid = _run(cfg, sim, _frames(75, then=KeyboardInterrupt()))
    (ended, reason, _), n = _session(tmp_path, sid)
    assert ended is not None and reason == "stopped_by_user" and n == 2   # minute 0 and the partial minute 1


def test_lost_camera_is_recorded_and_still_raised(tmp_path):
    cfg, sim = _cfg(tmp_path)
    with pytest.raises(CameraLost):
        _run(cfg, sim, _frames(65, then=CameraLost("Camera 0 has been unreachable")))
    con = sqlite3.connect(tmp_path / "d.db")
    reason, n = con.execute("SELECT s.end_reason, COUNT(m.minute) FROM sessions s "
                            "LEFT JOIN minutes m ON m.session_id = s.id").fetchone()
    con.close()
    assert reason == "camera_lost" and n == 2


def test_unexpected_error_is_recorded_as_error(tmp_path):
    cfg, sim = _cfg(tmp_path)
    with pytest.raises(ValueError):
        _run(cfg, sim, _frames(10, then=ValueError("boom")))
    con = sqlite3.connect(tmp_path / "d.db")
    reason = con.execute("SELECT end_reason FROM sessions").fetchone()[0]
    con.close()
    assert reason == "error: ValueError"


def test_older_database_gets_the_column(tmp_path):
    db = tmp_path / "old.db"
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE sessions (id INTEGER PRIMARY KEY AUTOINCREMENT, label TEXT NOT NULL, source_kind TEXT, "
                "started_at REAL NOT NULL, ended_at REAL, model TEXT, device TEXT, settings_json TEXT)")
    con.execute("INSERT INTO sessions (label, started_at, ended_at) VALUES ('old', 1, 2)")
    con.commit()
    con.close()
    con = storage.connect(db)
    assert con.execute("SELECT end_reason FROM sessions").fetchone() == (None,)
    con.close()
