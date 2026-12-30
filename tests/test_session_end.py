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


# --- graceful shutdown: Terminal closed / kill, and a second Ctrl+C while saving -------------------

import os
import signal
import time

from ceapp import shutdown


def _signal_self(sig):
    os.kill(os.getpid(), sig)
    time.sleep(0.05)            # the handler runs in the main thread at the next bytecode


def _frames_then_signal(seconds, sig, fps=4.0):
    frame = np.zeros((720, 1280, 3), np.uint8)
    for i in range(int(seconds * fps)):
        yield i / fps, [frame]
    _signal_self(sig)
    yield seconds, [frame]      # never reached when the signal stops the session


def test_sigterm_saves_like_ctrl_c(tmp_path):
    cfg, sim = _cfg(tmp_path)
    before = signal.getsignal(signal.SIGTERM)
    sid = _run(cfg, sim, _frames_then_signal(75, signal.SIGTERM))
    (ended, reason, _), n = _session(tmp_path, sid)
    assert ended is not None and reason == "stopped_by_system" and n == 2
    assert signal.getsignal(signal.SIGTERM) is before        # handler restored after the session


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="no SIGHUP on Windows")
def test_terminal_closed_saves(tmp_path):
    cfg, sim = _cfg(tmp_path)
    sid = _run(cfg, sim, _frames_then_signal(65, signal.SIGHUP))
    (ended, reason, _), n = _session(tmp_path, sid)
    assert reason == "stopped_by_system" and n == 2


def test_second_ctrl_c_while_saving_does_not_cut_the_save(tmp_path, monkeypatch):
    cfg, sim = _cfg(tmp_path)
    real_end = storage.end_session
    pressed = []

    def impatient_end(con, sid, reason=None):
        pressed.append(True)
        _signal_self(signal.SIGINT)          # second Ctrl+C just before the session is marked finished
        real_end(con, sid, reason)

    monkeypatch.setattr(storage, "end_session", impatient_end)
    sid = _run(cfg, sim, _frames(75, then=KeyboardInterrupt()))
    (ended, reason, _), n = _session(tmp_path, sid)
    assert pressed and ended is not None and reason == "stopped_by_user" and n == 2


def test_saving_holds_back_signals_and_restores_handlers():
    before = signal.getsignal(signal.SIGINT)
    msgs = []
    with shutdown.saving(msgs.append) as got:
        _signal_self(signal.SIGINT)
        _signal_self(signal.SIGINT)
    assert got == [signal.SIGINT, signal.SIGINT] and len(msgs) == 1 and "Still saving" in msgs[0]
    assert signal.getsignal(signal.SIGINT) is before


def test_helpers_do_nothing_outside_the_main_thread():
    import threading
    errors = []

    def worker():
        try:
            with shutdown.stop_signals_as_ctrl_c(), shutdown.saving(None):
                pass
        except Exception as e:      # pragma: no cover
            errors.append(e)

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert errors == []
