"""Live reader keeps only the newest frame, so slow inference does not fall behind live."""
import time

import numpy as np

from ceapp.pipeline import LatestFrameCapture


class FakeLiveCam:
    """Produces numbered frames at `fps` for `n` frames, then ends."""

    def __init__(self, fps=100.0, n=10_000):
        self.fps, self.n, self.i, self.released = fps, n, 0, False

    def isOpened(self):
        return not self.released

    def read(self):
        if self.released or self.i >= self.n:
            return False, None
        time.sleep(1.0 / self.fps)
        self.i += 1
        return True, np.full((2, 2), self.i, dtype=np.int32)

    def get(self, prop):
        return self.fps

    def release(self):
        self.released = True


def test_slow_consumer_gets_newest_frame_and_skips_old_ones():
    cam = FakeLiveCam(fps=200)
    cap = LatestFrameCapture(cam)
    try:
        ok, first = cap.read()
        assert ok
        time.sleep(0.25)                     # "slow inference": many frames arrive meanwhile
        ok, fr = cap.read()
        assert ok
        produced = cam.i
        arrived = int(fr[0, 0]) - int(first[0, 0])
        # Count what the camera really produced: sleep() granularity differs between runners
        # (the macOS CI VM delivered 15-19 frames in 0.25 s instead of ~50).
        assert arrived >= 5
        assert produced - int(fr[0, 0]) <= 3  # we got (nearly) the newest frame
        assert cap.skipped >= arrived - 2    # the frames in between were dropped, not queued
    finally:
        cap.release()


def test_never_returns_the_same_frame_twice():
    cap = LatestFrameCapture(FakeLiveCam(fps=100))
    try:
        seen = [int(cap.read()[1][0, 0]) for _ in range(5)]
        assert seen == sorted(set(seen))
    finally:
        cap.release()


def test_stream_end_and_stall_report_failure():
    cap = LatestFrameCapture(FakeLiveCam(fps=500, n=3), stall_s=0.5)
    try:
        results = [cap.read()[0] for _ in range(6)]
        assert results[-1] is False          # caller's reconnect logic takes over
        assert not cap.isOpened()
    finally:
        cap.release()


def test_counters_add_up_and_report_how_long_a_frame_waited():
    cap = LatestFrameCapture(FakeLiveCam(fps=200, n=60))
    try:
        got = 0
        while True:
            ok, _ = cap.read()
            if not ok:
                break
            got += 1
            time.sleep(0.02)                 # slower than the camera
        st = cap.stats()
        assert st["given"] == got >= 1
        assert st["received"] == 60
        # every received frame was either handed out or replaced by a newer one (at most one left over)
        assert st["received"] - st["given"] - st["skipped"] in (0, 1)
        assert st["skipped"] > 0
        assert st["last_age_s"] is not None and 0.0 <= st["last_age_s"] < 1.0
    finally:
        cap.release()


def test_frame_age_uses_the_given_clock():
    now = [100.0]
    cap = LatestFrameCapture(FakeLiveCam(fps=1000, n=1), clock=lambda: now[0])
    try:
        time.sleep(0.05)                     # the single frame arrives at clock 100.0
        now[0] = 102.5                       # the app is 2.5 s late picking it up
        ok, _ = cap.read()
        assert ok and abs(cap.last_age_s - 2.5) < 1e-9
        assert cap.stats()["received"] == 1 and cap.stats()["skipped"] == 0
    finally:
        cap.release()


class SlowReadCam(FakeLiveCam):
    """Flags a release() that happens while read() is still running in another thread."""

    def __init__(self):
        super().__init__(fps=20)
        self.reading = False
        self.released_during_read = False

    def read(self):
        self.reading = True
        try:
            return super().read()
        finally:
            self.reading = False

    def release(self):
        self.released_during_read |= self.reading
        super().release()


def test_release_never_races_the_reader_thread_and_the_thread_ends():
    for _ in range(20):
        cam = SlowReadCam()
        cap = LatestFrameCapture(cam)
        assert cap.read()[0]
        cap.release()
        assert not cap.reader_alive            # nothing left running in native code at exit
        assert cam.released and not cam.released_during_read


def test_release_of_a_camera_that_never_opened():
    cam = FakeLiveCam()
    cam.released = True                          # isOpened() is False: no thread is started
    cap = LatestFrameCapture(cam)
    assert cap.read() == (False, None)
    cap.release()
    assert not cap.reader_alive


def test_session_end_closes_live_cameras_at_once(tmp_path):
    """pipeline.run must release live cameras itself; leaving it to garbage collection left reader
    threads inside FFmpeg at exit and the process aborted after saving (live test, 2026-12-28)."""
    from ceapp import privacy
    from ceapp.config import load_config
    from ceapp.pipeline import open_sources, run
    from ceapp.simulate import demo_setup

    over, sim = demo_setup(1, 1, 3)
    over["storage"] = {"database": str(tmp_path / "d.db")}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None)
    over["source"] = dict(over.get("source", {}), max_minutes=0.03)
    cfg = load_config(overrides=over)
    caps = []

    def opener(src):
        c = LatestFrameCapture(FakeLiveCam(fps=50))
        caps.append(c)
        return c, "stream"

    frames, kind = open_sources(["live0"], opener=opener)
    try:
        run(cfg, frames=frames, source_kind=kind, quiet=True, sim=sim)
    finally:
        privacy.disable()
    assert caps and all(not c.reader_alive for c in caps)
    assert all(c._cap.released for c in caps)
