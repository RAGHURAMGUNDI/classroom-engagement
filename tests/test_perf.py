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
    pose = RTMLibPose(models, "crowded", "cpu")
    pose(np.zeros((720, 1280, 3), np.uint8))
    assert "one_stage_model" in pose.stage_ms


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
