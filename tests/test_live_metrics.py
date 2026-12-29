"""Per-minute live-speed and reliability numbers stored for the class-test pass marks
(delay from frame arrival to result, frames skipped, reconnects, best single camera)."""
import sqlite3

import numpy as np

from ceapp.pipeline import LatestFrameCapture, _live_delays, _skipped_total, open_sources
from test_latest_frame import FakeLiveCam


class Clock:
    def __init__(self, step=0.5):
        self.t, self.step = 0.0, step

    def __call__(self):
        self.t += self.step
        return self.t


class AgedCap:
    """Stream whose frames report how long they waited in a newest-frame reader."""

    def __init__(self, n, age=0.25, skipped=0, opens_ok=True):
        self.n, self.last_age_s, self.skipped, self.opens_ok = n, age, skipped, opens_ok

    def isOpened(self):
        return self.opens_ok

    def read(self):
        if self.n > 0:
            self.n -= 1
            return True, np.zeros((4, 4, 3), np.uint8)
        return False, None

    def get(self, prop):
        return 25.0

    def release(self):
        pass


def test_delay_is_reader_wait_plus_time_after_hand_over():
    clock = Clock(step=0.5)
    frames, _ = open_sources(["rtsp://192.168.1.50/s"], opener=lambda s: (AgedCap(10, age=0.25), "stream"),
                             sleep=lambda x: None, clock=clock)
    next(frames)
    st = frames.state
    got = st["got_at"][0]
    d = _live_delays(st, got + 0.4)          # result ready 0.4 s after the hand-over
    assert len(d) == 1 and abs(d[0] - 0.65) < 1e-9
    assert _live_delays(st, got + 1.0) == []  # the same frame is not counted twice


def test_files_have_no_live_delay(tmp_path):
    st = {"got_at": [None, None], "frame_age_s": [None, None]}
    assert _live_delays(st, 10.0) == []


def test_skipped_frames_survive_a_reconnect():
    plan = iter([AgedCap(2, skipped=7), AgedCap(0, opens_ok=False), AgedCap(50, skipped=3)])
    frames, _ = open_sources(["rtsp://192.168.1.50/s"], opener=lambda s: (next(plan), "stream"),
                             sleep=lambda x: None, clock=Clock(), reconnect_timeout_s=60)
    for _ in range(15):
        next(frames)
    assert frames.state["reconnects"][0] == 1
    # 7 from the first connection, 0 from the failed retry, 3 from the current one
    assert _skipped_total(frames.state) == 10


def test_session_stores_live_speed_and_best_camera(tmp_path):
    from ceapp import privacy
    from ceapp.config import load_config
    from ceapp.pipeline import run
    from ceapp.simulate import demo_setup

    over, sim = demo_setup(1, 1, 3)
    db = tmp_path / "d.db"
    over["storage"] = {"database": str(db)}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None)
    over["source"] = dict(over.get("source", {}), max_minutes=0.03)
    cfg = load_config(overrides=over)
    frames, kind = open_sources(["live0"], opener=lambda s: (LatestFrameCapture(FakeLiveCam(fps=200)), "stream"))
    try:
        sid = run(cfg, frames=frames, source_kind=kind, quiet=True, sim=sim)
    finally:
        privacy.disable()
    con = sqlite3.connect(db)
    row = con.execute("SELECT live_delay_s_max, live_delay_s_p95, frames_skipped, camera_reconnects, "
                      "people_best_camera, people_mean FROM minutes WHERE session_id=?", (sid,)).fetchone()
    con.close()
    dmax, p95, skipped, rec, best, pm = row
    assert dmax is not None and 0 <= p95 <= dmax < 5
    assert skipped > 0            # the fake camera is faster than the analysis
    assert rec == 0
    assert best is not None and best >= 0 and pm is not None
