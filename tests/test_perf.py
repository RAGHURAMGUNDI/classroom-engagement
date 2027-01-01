"""CPU profiler (profile_cpu.py): per-step timings through the real rtmlib + ONNX Runtime path,
using the stand-in ONNX models (timings here say nothing about the real models' speed)."""

import json

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("rtmlib")

from ceapp import perf  # noqa: E402
from ceapp.pose import RTMLibPose  # noqa: E402
from ceapp.stub_onnx import write_preset  # noqa: E402


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    write_preset(d, "lightweight")
    write_preset(d, "crowded")
    return d


def test_two_stage_records_every_step(models):
    pose = RTMLibPose(models, "lightweight", "cpu")
    pose(np.zeros((720, 1280, 3), np.uint8), scale=0.5)
    for step in ("resize", "detector_prepare", "detector_model", "detector_decode",
                 "keypoints_prepare", "keypoints_model", "keypoints_decode"):
        assert pose.stage_ms.get(step, -1) >= 0, step
    parts = sum(pose.stage_ms[s] for s in ("detector_prepare", "detector_model", "detector_decode"))
    assert parts <= pose.stage_ms["detector_total"] + 1e-6


def test_timings_reset_each_call(models):
    pose = RTMLibPose(models, "lightweight", "cpu")
    img = np.zeros((720, 1280, 3), np.uint8)
    pose(img)
    first = dict(pose.stage_ms)
    pose(img)
    assert set(pose.stage_ms) == set(first)              # not accumulated across frames
    assert pose.stage_ms["detector_model"] < 10 * first["detector_model"] + 50


def test_one_stage_records_model_time(models):
    from ceapp.config import load_config
    pose = RTMLibPose(models, "crowded", "cpu")
    pose(np.zeros((720, 1280, 3), np.uint8))
    assert "one_stage_model" in pose.stage_ms
    # The profiler reports it too (CI run 2027-01-01: the crowded preset's model time was missing
    # from the table, so 'process' was wrongly named the slowest step).
    r = perf.profile_frames(pose, perf._processor(load_config()), [np.zeros((720, 1280, 3), np.uint8)], repeats=1)
    assert r["steps_ms_median"]["one_stage_model"] > 0 and r["slowest_step"] == "one_stage_model"


def test_crowd_frame_places_the_photo():
    photo = np.full((64, 64, 3), 255, np.uint8)
    img = perf.crowd_frame(12, photo=photo)
    assert img.shape == (720, 1280, 3)
    white = (img == 255).all(axis=2)
    # 12 separate squares of the photo: count connected blobs along rows/cols
    import cv2
    n, _ = cv2.connectedComponents(white.astype(np.uint8))
    assert n - 1 == 12
    assert not (perf.crowd_frame(0, photo=photo) == 255).any()


def test_profile_frames_and_cli(models, tmp_path, monkeypatch):
    from ceapp.config import load_config
    pose = RTMLibPose(models, "lightweight", "cpu")
    r = perf.profile_frames(pose, perf._processor(load_config()), [np.zeros((720, 1280, 3), np.uint8)], repeats=2)
    assert r["frames"] == 2 and r["people_found_median"] == 1
    assert set(r["steps_ms_median"]) == set(perf.STEPS) and r["slowest_step"] in perf.STEPS
    assert r["total_ms_median"] > 0

    # CLI end to end with the stand-in models and a tiny local video (no photo download)
    import cv2
    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(30):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    cfg = _cfg_file(tmp_path, models)
    out = tmp_path / "p.json"
    assert perf.main(["--config", str(cfg), "--video", str(vid), "--repeats", "1", "--out", str(out)]) == 0
    data = json.loads(out.read_text())
    assert data["results"][0]["input"] == "video" and data["machine"]["cpu_count"] >= 1
    assert data["results"][0]["frames"] >= 1


def _cfg_file(tmp_path, models_dir):
    import yaml
    from ceapp.config import project_path
    cfg = yaml.safe_load(project_path("config.yaml").read_text())
    cfg["model"].update(models_dir=str(models_dir), preset="lightweight")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


def test_missing_models_exit_2(tmp_path):
    cfg = _cfg_file(tmp_path, tmp_path / "none")
    assert perf.main(["--config", str(cfg), "--people", "1", "--repeats", "1"]) == 2


# ------------------------------------------------------------ model.cpu_threads

def test_resolve_cpu_threads(monkeypatch):
    import os
    from ceapp.pose import resolve_cpu_threads
    assert resolve_cpu_threads(None) is None and resolve_cpu_threads("default") is None
    assert resolve_cpu_threads(3) == 3
    if hasattr(os, "sched_getaffinity"):
        assert resolve_cpu_threads("all") == len(os.sched_getaffinity(0))
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)   # macOS path
    monkeypatch.setattr(os, "cpu_count", lambda: 8)
    assert resolve_cpu_threads("all") == 8
    for bad in (0, -1, 2.5, True, "many"):
        with pytest.raises(ValueError, match="cpu_threads"):
            resolve_cpu_threads(bad)


@pytest.mark.parametrize("preset", ["lightweight", "crowded"])
def test_cpu_sessions_use_the_thread_setting(models, preset):
    pose = RTMLibPose(models, preset, "cpu", cpu_threads=2)
    parts = [pose._pose] if preset == "crowded" else [pose._det, pose._pose]
    for m in parts:
        assert m.session.get_session_options().intra_op_num_threads == 2
    k, _ = pose(np.zeros((720, 1280, 3), np.uint8))   # still decodes the same way
    assert len(k) == 1
    default = RTMLibPose(models, preset, "cpu", cpu_threads="default")
    assert default.cpu_threads is None
    assert default._pose.session.get_session_options().intra_op_num_threads == 0   # ONNX Runtime decides


def test_config_rejects_bad_cpu_threads():
    from ceapp.config import ConfigError, load_config
    assert load_config()["model"]["cpu_threads"] == "all"
    assert load_config(overrides={"model": {"cpu_threads": 4}})["model"]["cpu_threads"] == 4
    with pytest.raises(ConfigError, match="cpu_threads"):
        load_config(overrides={"model": {"cpu_threads": "fast"}})


def test_profiler_compares_thread_settings(models, tmp_path, capsys):
    import cv2
    vid = tmp_path / "v.avi"
    w = cv2.VideoWriter(str(vid), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(15):
        w.write(np.zeros((240, 320, 3), np.uint8))
    w.release()
    out = tmp_path / "p.json"
    assert perf.main(["--config", str(_cfg_file(tmp_path, models)), "--video", str(vid), "--repeats", "1",
                      "--threads", "default,1", "--out", str(out)]) == 0
    rows = json.loads(out.read_text())["results"]
    assert [r["cpu_threads"] for r in rows] == ["default", 1] and rows[1]["threads_used"] == 1
    assert "model.cpu_threads = 'default'" in capsys.readouterr().out


def test_batched_crops_equal_rtmlib_preprocess(models):
    """The faster float32 batch normalisation feeds the model the same numbers as rtmlib's own
    per-crop preprocess (checked by capturing the model input)."""
    rng = np.random.default_rng(1)
    img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    pose = RTMLibPose(models, "lightweight", "cpu")
    boxes = [[100, 80, 220, 400], [600, 50, 700, 300], [1000, 300, 1270, 710], [5, 5, 40, 90]]
    seen = {}
    real_run = pose._pose.session.run

    sess = pose._pose.session

    class Wrap:
        def get_inputs(self):
            return sess.get_inputs()

        def get_outputs(self):
            return sess.get_outputs()

        def run(self, names, feed):
            seen["x"] = next(iter(feed.values())).copy()
            return real_run(names, feed)

    pose._pose.session = Wrap()
    pose._keypoints_batched(img, boxes)
    pose._pose.session = sess
    ref = np.stack([pose._pose.preprocess(img, b)[0].transpose(2, 0, 1) for b in boxes]).astype(np.float32)
    assert seen["x"].shape == ref.shape == (4, 3, 256, 192)
    assert seen["x"].dtype == np.float32 and seen["x"].flags["C_CONTIGUOUS"]
    assert np.allclose(seen["x"], ref, atol=1e-4)
