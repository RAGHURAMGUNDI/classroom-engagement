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
        ok, _ = cap.read()
        assert ok
        time.sleep(0.25)                     # "slow inference": ~50 frames arrive meanwhile
        ok, fr = cap.read()
        assert ok
        produced = cam.i
        assert produced - int(fr[0, 0]) <= 3  # we got (nearly) the newest frame
        assert cap.skipped >= 20             # old frames were dropped, not queued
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
