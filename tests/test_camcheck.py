"""check-cameras: frame rate, pauses, dark and frozen pictures, allowlist (fake cameras and clock)."""
import numpy as np
import pytest

from ceapp import camcheck, privacy


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class FakeCam:
    """Each read advances the fake clock by dt (or by a pause at frame `pause_at`)."""

    def __init__(self, clock, dt=0.1, level=120, moving=True, opened=True, fail_after=None,
                 pause_at=None, pause_s=0.0, shape=(480, 640, 3)):
        self.clock, self.dt, self.level, self.moving = clock, dt, level, moving
        self.opened, self.fail_after, self.pause_at, self.pause_s = opened, fail_after, pause_at, pause_s
        self.shape, self.n, self.released = shape, 0, False

    def isOpened(self):
        return self.opened

    def read(self):
        self.clock.t += self.pause_s if self.n == self.pause_at else self.dt
        self.n += 1
        if self.fail_after is not None and self.n > self.fail_after:
            return False, None
        f = np.full(self.shape, self.level, np.uint8)
        if self.moving:
            f[(self.n * 7) % self.shape[0]:, :] = (self.level + 60) % 256
        return True, f

    def release(self):
        self.released = True


def _watch(src, cam, clock, seconds=10.0, need=2.0, approved=()):
    try:
        return camcheck.watch(src, seconds, need, approved, opener=lambda s: cam, clock=clock,
                              sleep=lambda s: setattr(clock, "t", clock.t + s))
    finally:
        privacy.disable()


def test_healthy_webcam():
    c = Clock()
    cam = FakeCam(c, dt=0.1)
    h = _watch(0, cam, c)
    assert h.status == "OK" and 9.5 <= h.fps <= 10.5
    assert h.size == (640, 480) and h.longest_gap_s == pytest.approx(0.1, abs=0.01)
    assert cam.released


def test_too_slow_camera_fails():
    c = Clock()
    h = _watch(0, FakeCam(c, dt=1.0), c, need=2.0)
    assert h.status == "FAIL" and "1.0 frames/s" in h.problems[0]


def test_pause_is_a_warning():
    c = Clock()
    h = _watch(0, FakeCam(c, dt=0.1, pause_at=20, pause_s=3.5), c)
    assert h.status == "WARN" and h.longest_gap_s == pytest.approx(3.5)
    assert "pause" in " ".join(h.warnings)


def test_dark_and_frozen_pictures_are_warned():
    c = Clock()
    h = _watch(0, FakeCam(c, level=3, moving=False), c)
    text = " ".join(h.warnings)
    assert h.status == "WARN" and "dark" in text and "did not change" in text


def test_camera_that_stops_sending():
    c = Clock()
    h = _watch(0, FakeCam(c, fail_after=5), c, seconds=10)
    # 5 frames in 10 s = 0.5 fps, and the trailing silence counts as a pause
    assert h.status == "FAIL" and h.longest_gap_s >= 9


def test_not_opened_and_no_frames():
    c = Clock()
    assert _watch(0, FakeCam(c, opened=False), c).error == "webcam could not be opened"
    h = _watch(0, FakeCam(c, fail_after=0), c, seconds=2)
    assert h.status == "FAIL" and h.problems == ["no frame in 2 s"]


def test_unapproved_network_camera_is_never_opened():
    c = Clock()
    opened = []
    h = camcheck.watch("rtsp://192.168.1.50/s", 5, 2, [], opener=lambda s: opened.append(s), clock=c)
    assert h.status == "FAIL" and "approved" in h.error and not opened
    assert "approved_camera_hosts" in camcheck.format_health(h)


def test_main_exit_codes_and_output(capsys):
    c = Clock()
    sleep = lambda s: setattr(c, "t", c.t + s)  # noqa: E731
    try:
        rc = camcheck.main(["--camera", "0", "--seconds", "5"], opener=lambda s: FakeCam(c), clock=c, sleep=sleep)
        out = capsys.readouterr().out
        assert rc == 0 and "[OK  ] Camera 0: webcam 640x480" in out and "nothing is saved" in out
        rc = camcheck.main(["--camera", "0", "--camera", "1", "--seconds", "5"],
                           opener=lambda s: FakeCam(c, opened=(s == "0")), clock=c, sleep=sleep)
        out = capsys.readouterr().out
        assert rc == 2 and "[FAIL] Camera 1" in out and "1 camera(s) not ready" in out
    finally:
        privacy.disable()


def test_bad_config_is_one_line(tmp_path, capsys):
    p = tmp_path / "c.yaml"
    p.write_text("model: [x\n")
    assert camcheck.main(["--config", str(p)]) == 2
    assert "Config problem" in capsys.readouterr().out
