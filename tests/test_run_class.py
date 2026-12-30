"""run_class: pre-class checks and the one-command start (no real camera, no real model)."""

import numpy as np
import pytest

from ceapp import classrun, readiness
from ceapp.config import load_config


class FakeCap:
    def __init__(self, opened=True, frames=3, shape=(480, 640, 3)):
        self.opened, self.frames, self.shape, self.released = opened, frames, shape, False

    def isOpened(self):
        return self.opened

    def read(self):
        if self.frames <= 0:
            return False, None
        self.frames -= 1
        return True, np.zeros(self.shape, np.uint8)

    def get(self, prop):
        return 25.0

    def release(self):
        self.released = True


def models_cfg(tmp_path, preset="lightweight", with_files=True):
    cfg = load_config(overrides={"model": {"models_dir": str(tmp_path / "m"), "preset": preset}})
    if with_files:
        d = tmp_path / "m" / preset
        d.mkdir(parents=True)
        for name in (["pose.onnx", "det.onnx"] if preset != "crowded" else ["pose.onnx"]):
            (d / name).write_bytes(b"x")
    return cfg


def test_models_missing_names_files_and_the_download_command(tmp_path):
    c = readiness.check_models(models_cfg(tmp_path, with_files=False))
    assert not c.ok and c.fatal
    assert "pose.onnx" in c.detail and "det.onnx" in c.detail
    assert "download_models.py --preset lightweight" in c.fix


def test_models_present(tmp_path):
    assert readiness.check_models(models_cfg(tmp_path)).ok
    assert readiness.check_models(models_cfg(tmp_path, preset="crowded")).ok  # one-stage: no detector file


def test_empty_model_file_counts_as_missing(tmp_path):
    cfg = models_cfg(tmp_path)
    (tmp_path / "m" / "lightweight" / "det.onnx").write_bytes(b"")
    assert not readiness.check_models(cfg).ok


def test_synthetic_backend_needs_no_model_files():
    cfg = load_config(overrides={"model": {"backend": "synthetic", "models_dir": "/nonexistent"}})
    assert readiness.check_models(cfg).ok


def test_bad_config_is_reported_not_raised():
    c, cfg = readiness.check_config(overrides={"privacy": {"min_group_size": 1}})
    assert cfg is None and not c.ok
    assert "min_group_size" in c.detail


def test_missing_config_file(tmp_path):
    c, cfg = readiness.check_config(str(tmp_path / "nope.yaml"))
    assert cfg is None and "not found" in c.detail


def test_storage_low_disk_fails(tmp_path):
    cfg = load_config(overrides={"storage": {"database": str(tmp_path / "db" / "c.db")}})
    assert readiness.check_storage(cfg).ok
    assert not readiness.check_storage(cfg, min_free_mb=1e15).ok
    assert not list((tmp_path / "db").iterdir())        # the write test leaves nothing behind


def test_webcam_probe_reads_one_frame_and_releases():
    caps = []

    def opener(src):
        caps.append(FakeCap(shape=(720, 1280, 3)))
        return caps[-1]

    c = readiness.probe_camera("0", [], opener=opener)
    assert c.ok and "1280x720" in c.detail
    assert caps[0].released and caps[0].frames == 2      # exactly one frame read


def test_webcam_not_opened_gives_mac_permission_hint():
    c = readiness.probe_camera(0, [], opener=lambda s: FakeCap(opened=False))
    assert not c.ok and "Privacy & Security" in c.fix


def test_camera_sending_no_frames_times_out():
    t = iter(range(0, 1000))
    c = readiness.probe_camera(0, [], opener=lambda s: FakeCap(frames=0), timeout_s=3, clock=lambda: next(t))
    assert not c.ok and "no frame" in c.detail


def test_unapproved_network_camera_is_never_opened():
    opened = []
    c = readiness.probe_camera("rtsp://192.168.1.77/stream", [], opener=lambda s: opened.append(s))
    assert not c.ok and "approved_camera_hosts" in c.fix
    assert opened == []
    c = readiness.probe_camera("rtsp://example.com/live", ["example.com"], opener=lambda s: opened.append(s))
    assert not c.ok and opened == []                     # approved name but not a private LAN address


def test_missing_video_file(tmp_path):
    c = readiness.probe_camera(str(tmp_path / "none.mp4"), [])
    assert not c.ok and "not found" in c.detail


def test_overrides_from_cameras():
    a = classrun.parse_args(["--camera", "0"])
    o = classrun.build_overrides(a)
    assert o["source"]["input"] == "0" and o["cameras"] == []
    assert o["source"]["label"].startswith("Class ")
    o = classrun.build_overrides(classrun.parse_args(["--camera", "0", "--camera", "1", "--label", "L1",
                                                      "--minutes", "50"]))
    assert [c["role"] for c in o["cameras"]] == ["front", "aux"]
    assert o["source"]["label"] == "L1" and o["source"]["max_minutes"] == 50


def _ready_env(monkeypatch, tmp_path):
    """Model files and storage in tmp; cameras faked."""
    models_cfg(tmp_path)
    monkeypatch.setattr(readiness, "check_python", lambda: readiness.Check("Python", True, "test"))
    return ["--no-dashboard", "--config", str(_cfg_file(tmp_path))]


def _cfg_file(tmp_path):
    import yaml
    from ceapp.config import DEFAULT_CONFIG
    cfg = yaml.safe_load(DEFAULT_CONFIG.read_text())
    cfg["model"]["models_dir"] = str(tmp_path / "m")
    cfg["storage"]["database"] = str(tmp_path / "out" / "c.db")
    p = tmp_path / "config.yaml"
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_main_check_only_passes_and_does_not_start(monkeypatch, tmp_path, capsys):
    base = _ready_env(monkeypatch, tmp_path)
    started = []
    rc = classrun.main(base + ["--check-only", "--camera", "0"], opener=lambda s: FakeCap(),
                       runner=lambda *a, **k: started.append(1))
    assert rc == 0 and started == []
    assert "All checks passed" in capsys.readouterr().out


def test_main_refuses_to_start_when_a_camera_fails(monkeypatch, tmp_path, capsys):
    base = _ready_env(monkeypatch, tmp_path)
    started = []
    rc = classrun.main(base + ["--camera", "0", "--camera", "1"],
                       opener=lambda s: FakeCap(opened=(str(s) == "0")), runner=lambda *a, **k: started.append(1))
    out = capsys.readouterr().out
    assert rc == 2 and started == []
    assert "[FAIL] Camera 1" in out and "Not started" in out


def test_main_starts_session_with_checked_config(monkeypatch, tmp_path):
    base = _ready_env(monkeypatch, tmp_path)
    got = {}

    def runner(cfg, preview=False):
        got["cfg"] = cfg
        return 7

    rc = classrun.main(base + ["--camera", "0", "--label", "Week 1", "--minutes", "55"],
                       opener=lambda s: FakeCap(), runner=runner)
    assert rc == 0
    cfg = got["cfg"]
    assert cfg["source"]["input"] == "0" and cfg["source"]["label"] == "Week 1"
    assert cfg["source"]["max_minutes"] == 55
    assert cfg["privacy"]["block_network"] and cfg["privacy"]["min_group_size"] >= 5


def test_dashboard_bound_to_localhost_and_closed_on_failure(monkeypatch, tmp_path):
    base = [a for a in _ready_env(monkeypatch, tmp_path) if a != "--no-dashboard"]
    procs = []

    class P:
        def __init__(self, cmd, **kw):
            self.cmd, self.terminated = cmd, False
            procs.append(self)

        def wait(self):
            return 0

        def terminate(self):
            self.terminated = True

    def boom(cfg, preview=False):
        raise RuntimeError("camera lost")

    with pytest.raises(RuntimeError):
        classrun.main(base + ["--camera", "0"], opener=lambda s: FakeCap(), runner=boom, popen=P)
    assert len(procs) == 1 and procs[0].terminated
    cmd = procs[0].cmd
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"
    assert cmd[cmd.index("--browser.gatherUsageStats") + 1] == "false"


def test_session_end_writes_the_one_page_summary(monkeypatch, tmp_path, capsys):
    from pathlib import Path

    from ceapp import storage

    base = _ready_env(monkeypatch, tmp_path)

    def runner(cfg, preview=False):
        con = storage.connect(Path(cfg["storage"]["database"]))
        sid = storage.start_session(con, cfg["source"]["label"], "webcam", "rtmpose-s", "cpu",
                                    {"cameras": 1, "privacy_checks": {"audit_connections": True}})
        storage.save_minute(con, sid, 0, {"class": {"people_mean": 20.0, "live_delay_s_max": 0.3}})
        storage.end_session(con, sid, "stopped_by_user")
        con.close()
        return sid

    rc = classrun.main(base + ["--camera", "0"], opener=lambda s: FakeCap(), runner=runner)
    out = capsys.readouterr().out
    page = tmp_path / "out" / "reports" / "summary_1.html"
    assert rc == 0 and page.exists() and page.with_suffix(".md").exists()
    assert "Live speed: PASS" in out and "Reliability: PASS" in out and "--sheet" in out


def test_summary_problem_never_breaks_the_shutdown(monkeypatch, tmp_path, capsys):
    base = _ready_env(monkeypatch, tmp_path)
    rc = classrun.main(base + ["--camera", "0"], opener=lambda s: FakeCap(), runner=lambda cfg, preview=False: 7)
    assert rc == 0 and "Summary not written" in capsys.readouterr().out
    rc = classrun.main(base + ["--camera", "0", "--no-summary"], opener=lambda s: FakeCap(),
                       runner=lambda cfg, preview=False: 7)
    assert rc == 0 and "Summary" not in capsys.readouterr().out


def _runner_that_stops(exc, record=True):
    from pathlib import Path

    from ceapp import storage

    def runner(cfg, preview=False):
        if record:
            con = storage.connect(Path(cfg["storage"]["database"]))
            sid = storage.start_session(con, cfg["source"]["label"], "webcam", "rtmpose-s", "cpu", {"cameras": 1})
            storage.save_minute(con, sid, 0, {"class": {"people_mean": 20.0}})
            storage.end_session(con, sid, "camera_lost")
            con.close()
        raise exc
    return runner


def test_camera_lost_is_a_plain_message_and_keeps_the_data(monkeypatch, tmp_path, capsys):
    from ceapp.pipeline import CameraLost

    base = _ready_env(monkeypatch, tmp_path)
    rc = classrun.main(base + ["--camera", "0"], opener=lambda s: FakeCap(),
                       runner=_runner_that_stops(CameraLost("Camera 0 has been unreachable for 120 s")))
    out = capsys.readouterr().out
    assert rc == 3 and "Traceback" not in out
    assert "stopped early: Camera 0 has been unreachable" in out and "saved as session 1" in out
    assert "check-cameras" in out and "Reliability: MISSED" in out
    assert (tmp_path / "out" / "reports" / "summary_1.html").exists()


def test_network_stop_before_anything_was_recorded(monkeypatch, tmp_path, capsys):
    from ceapp.pipeline import NetworkViolation

    base = _ready_env(monkeypatch, tmp_path)
    rc = classrun.main(base + ["--camera", "0"], opener=lambda s: FakeCap(),
                       runner=_runner_that_stops(NetworkViolation("Stopped: connection to 8.8.8.8"), record=False))
    out = capsys.readouterr().out
    assert rc == 3 and "Nothing was recorded" in out


def test_ctrl_c_during_checks(monkeypatch, tmp_path, capsys):
    base = _ready_env(monkeypatch, tmp_path)

    def opener(src):
        raise KeyboardInterrupt

    started = []
    rc = classrun.main(base + ["--camera", "0"], opener=opener, runner=lambda *a, **k: started.append(1))
    assert rc == 130 and not started and "Nothing was started" in capsys.readouterr().out
