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


def test_best_lag_with_few_samples_does_not_crash():
    """Regression (round-5 real-CCTV benchmark): a slow CPU gave few samples per minute and
    a max lag longer than the series; the slicing wrapped and raised ValueError."""
    from ceapp.research.synchrony import best_lag
    rng = np.random.default_rng(0)
    for n in range(6, 20):
        a, b = rng.normal(size=n), rng.normal(size=n)
        lag = best_lag(a, b, dt=0.5, max_lag_s=30.0)
        assert lag is None or abs(lag) <= (n - 4) * 0.5


def test_many_mixed_resolution_cameras_with_outage_and_slow_sampling():
    """Regression (round-5 real-CCTV benchmark): 6-8 cameras of mixed resolution, one camera down
    for a while, and slow sampling (few frames per minute) must not stop the session."""
    from pathlib import Path
    from ceapp import storage
    from ceapp.config import load_config
    from ceapp.pipeline import SessionProcessor, camera_specs
    rng = np.random.default_rng(0)
    sizes = [(720, 1280), (576, 720), (1080, 1920), (1080, 1920), (720, 1280), (720, 1280)]

    def person(h, w):
        cx, cy, s = rng.uniform(100, w - 100), rng.uniform(100, h - 100), rng.uniform(5, 60)
        offs = np.array([[0, -1], [-.2, -1.1], [.2, -1.1], [-.4, -1], [.4, -1], [-1, 0], [1, 0], [-1.2, 1], [1.2, 1],
                         [-1.3, 2], [1.3, 2], [-.6, 2], [.6, 2], [-.6, 3], [.6, 3], [-.6, 4], [.6, 4]])
        return np.array([cx, cy]) + s * offs, rng.uniform(0, 1, 17)

    for dt in (0.5, 3.0):
        cfg = load_config(overrides={"cameras": [{"input": f"x{i}", "role": "front" if i == 0 else "aux"} for i in range(6)],
                                     "privacy": {"retention_days": None}, "fusion": {"max_cameras": 6}})
        con = storage.connect(Path(":memory:"))
        sid = storage.start_session(con, "t", "file", "m", "cpu", {})
        proc = SessionProcessor(cfg, con, sid, camera_specs(cfg))
        t = 0.0
        while t < 180:
            res, hws = [], []
            for c, (h, w) in enumerate(sizes):
                if c == 1 and 60 < t < 120:
                    res.append((np.zeros((0, 17, 2)), np.zeros((0, 17)))); hws.append((720, 1280)); continue
                ks = [person(h, w) for _ in range(int(rng.integers(0, 4)))]
                res.append((np.array([k for k, _ in ks]).reshape(-1, 17, 2), np.array([s for _, s in ks]).reshape(-1, 17)))
                hws.append((h, w))
            proc.process(t, res, hws, 10.0)
            t += dt
            if t % 60 == 0:
                proc.flush_minute(int(t // 60) - 1)



def test_more_than_three_cameras_is_refused_by_default():
    from ceapp.config import ConfigError, load_config
    with pytest.raises(ConfigError, match="at most 3"):
        load_config(overrides={"cameras": [{"input": f"x{i}"} for i in range(4)]})
    load_config(overrides={"cameras": [{"input": f"x{i}"} for i in range(3)]})


def test_adaptive_fusion_keeps_confirmed_and_strong_single_views():
    from ceapp.research.fusion import adaptive_fuse

    class V:
        def __init__(self, xy, cam, q):
            self.room, self.room_cov, self.cam, self.quality, self.occlusion, self.n_views = (
                np.array(xy, float), np.eye(2) * 0.01, cam, q, 0.0, 1)
    a = [V((0, 0), 0, 0.9), V((5, 5), 0, 0.35)]           # second: weak, cam 0 only
    b = [V((0.05, 0), 1, 0.8), V((9, 9), 1, 0.9)]          # (9,9): strong, cam 1 only
    out = adaptive_fuse([a, b], cam_weights=[1.0, 1.0], min_scores=[0.0, 0.0], min_support=0.5)
    pos = sorted(tuple(np.round(p.room, 1)) for p in out)
    assert pos == [(0.0, 0.0), (9.0, 9.0)]                 # weak single view suppressed
    out = adaptive_fuse([a, b], cam_weights=[1.0, 0.3], min_scores=[0.0, 0.0], min_support=0.5)
    assert len(out) == 1                                   # camera 1 down-weighted


class FineClock(Clock):
    def __call__(self):
        self.t += 0.05
        return self.t


@pytest.mark.parametrize("max_wait,limit", [(3.0, 3.5), (1.0, 1.5)])
def test_camera_back_is_picked_up_within_the_longest_retry_wait(max_wait, limit):
    """Live test 2026-12-28: a 20 s outage was recorded as 26 s because the next retry came up to 8 s
    after the camera was back. Retries now come at most max_retry_wait_s apart."""
    clock = FineClock()
    state = {"opens": 0}
    drop_at, back_at = {}, 20.0

    class Cam(FakeCap):
        def read(self):
            if state["opens"] == 1 and clock.t >= 5.0:      # the first connection drops at about 5 s
                drop_at.setdefault("t", clock.t)
                return False, None
            return True, np.zeros((4, 4, 3), np.uint8)

    def opener(s):
        state["opens"] += 1
        ok = state["opens"] == 1 or clock.t >= drop_at.get("t", 0) + back_at
        return Cam(10**6, opens_ok=ok), "stream"

    frames, _ = open_sources(["rtsp://192.168.1.50/s"], opener=opener, sleep=lambda x: None, clock=clock,
                             reconnect_timeout_s=120, max_retry_wait_s=max_wait)
    while frames.state["reconnects"][0] == 0:
        next(frames)
    recorded = frames.state["dropout_s"][0]
    assert back_at <= recorded <= back_at + limit
