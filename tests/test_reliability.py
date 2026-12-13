"""Deployment reliability: camera reconnection and config validation."""

import numpy as np
import pytest

from ceapp.pipeline import open_sources


class FakeCap:
    """A stream that delivers `ok_reads` frames, then fails (until re-opened)."""

    def __init__(self, ok_reads, opens_ok=True):
        self.left, self.opens_ok = ok_reads, opens_ok

    def isOpened(self):
        return self.opens_ok

    def read(self):
        if self.left > 0:
            self.left -= 1
            return True, np.zeros((4, 4, 3), np.uint8)
        return False, None

    def get(self, prop):
        return 30.0

    def release(self):
        pass


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 0.5
        return self.t


def test_stream_reconnects_after_drop():
    plan = iter([FakeCap(3), FakeCap(0, opens_ok=False), FakeCap(100)])   # drop, failed retry, recovery
    clock = Clock()
    frames, kind = open_sources(["rtsp://192.168.1.50/s"], opener=lambda s: (next(plan), "stream"),
                                sleep=lambda x: None, clock=clock, reconnect_timeout_s=60)
    got = [fl for _, (t, fl) in zip(range(12), frames)]
    assert kind == "stream" and sum(f[0] is not None for f in got) >= 8
    assert frames.state["reconnects"][0] == 1 and frames.state["dropout_s"][0] > 0


def test_stream_gives_up_after_timeout():
    plan = iter([FakeCap(2)] + [FakeCap(0, opens_ok=False)] * 500)
    frames, _ = open_sources(["rtsp://192.168.1.50/s"], opener=lambda s: (next(plan), "stream"),
                             sleep=lambda x: None, clock=Clock(), reconnect_timeout_s=10)
    with pytest.raises(RuntimeError, match="unreachable"):
        for _ in range(1000):
            next(frames)


def test_two_cameras_one_down_keeps_the_other():
    plans = {"a": iter([FakeCap(100)]), "b": iter([FakeCap(2)] + [FakeCap(0, opens_ok=False)] * 100)}
    frames, _ = open_sources(["rtsp://a", "rtsp://b"], opener=lambda s: (next(plans[s[-1]]), "stream"),
                             sleep=lambda x: None, clock=Clock(), reconnect_timeout_s=1000)
    got = [fl for _, (t, fl) in zip(range(10), frames)]
    assert all(f[0] is not None for f in got) and any(f[1] is None for f in got)


def test_config_validation_reports_all_problems():
    from ceapp.config import ConfigError, load_config, validate_config
    assert validate_config(load_config()) == []
    bad = load_config(validate=False, overrides={"privacy": {"min_group_size": 1}, "model": {"device": "gpu"},
                                                 "cameras": [{"role": "side", "homography": [[1, 0], [0, 1]]}],
                                                 "audio": {"enabled": True, "approved": False}})
    probs = validate_config(bad)
    assert len(probs) >= 4 and any("approval" in x for x in probs)
    with pytest.raises(ConfigError):
        load_config(overrides={"model": {"preset": "huge"}})


def test_ongoing_outage_is_counted():
    """Regression (round-5 RTSP benchmark): an outage still going on, or in the last partial minute,
    was recorded as 0 s. _outage_total adds ongoing outages to the finished ones."""
    from ceapp.pipeline import _outage_total
    plans = {"a": iter([FakeCap(1000)]), "b": iter([FakeCap(2)] + [FakeCap(0, opens_ok=False)] * 100)}
    frames, _ = open_sources(["rtsp://192.168.1.50/a", "rtsp://192.168.1.50/b"],
                             opener=lambda s: (next(plans[s[-1]]), "stream"),
                             sleep=lambda x: None, clock=Clock(), reconnect_timeout_s=600)
    for _ in range(10):
        next(frames)
    assert frames.state["dropout_s"][1] == 0           # camera b never reconnected: nothing "finished"
    assert _outage_total(frames.state) > 0              # but its ongoing outage is counted
