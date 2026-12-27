"""Issue 2: model I/O contract through the REAL rtmlib + ONNX Runtime code path.

Uses stand-in ONNX files with the released models' input/output shapes and
fixed outputs (src/ceapp/stub_onnx.py). This proves the decoding chain
(letterbox ratio, SimCC decoding, affine back to the image, our rescaling) is
right. It does NOT prove the real models detect people well: run
verify_pose_backend.py with the real files for that.
"""

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("rtmlib")

from ceapp.pose import RTMLibPose  # noqa: E402
from ceapp.stub_onnx import write_preset  # noqa: E402

IMG = np.zeros((720, 1280, 3), np.uint8)


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    d = tmp_path_factory.mktemp("models")
    for p in ("lightweight", "balanced", "crowded"):
        write_preset(d, p)
    return d


def _check(k, s, n=1):
    assert k.shape == (n, 17, 2) and s.shape == (n, 17)
    assert np.all(np.isfinite(k)) and np.allclose(s, 0.9, atol=1e-5)


@pytest.mark.parametrize("preset,det_side", [("lightweight", 416), ("balanced", 640)])
def test_two_stage_decodes_to_image_pixels(models, preset, det_side):
    k, s = RTMLibPose(models, preset, "cpu")(IMG)
    _check(k, s)
    ratio = min(det_side / 720, det_side / 1280)              # YOLOX letterbox
    box = np.array([100, 80, 180, 300]) / ratio               # stub box, back in image pixels
    centre = np.array([(box[0] + box[2]) / 2, (box[1] + box[3]) / 2])
    assert np.allclose(k[0, 1], centre, atol=1.0)              # crop centre -> box centre
    assert k[0, 0, 1] < centre[1] - 50                         # nose above centre (no x/y swap)
    assert k[0, 5, 0] > k[0, 6, 0]                             # left shoulder on image right


def test_one_stage_rtmo(models):
    k, s = RTMLibPose(models, "crowded", "cpu")(IMG)
    _check(k, s)
    assert np.allclose(k[0, 1], [480, 550], atol=1.0)          # (240,275)/0.5
    assert np.allclose(k[0, 0], [480, 350], atol=1.0)


def test_dynamic_resolution_rescales_back(models):
    pose = RTMLibPose(models, "lightweight", "cpu")
    full, _ = pose(IMG)
    half, _ = pose(IMG, scale=0.5)
    # The stub box is fixed in model-input space. The letterbox ratio doubles for a
    # half-size image and our code divides by scale=0.5, so both runs must land on
    # the same full-resolution pixels (a missing /scale would halve them).
    assert np.allclose(half[0, 1], full[0, 1], atol=2.0)


def test_tiled_detection_runs(models):
    k, s = RTMLibPose(models, "lightweight", "cpu")(IMG, tiles=True)
    assert k.ndim == 3 and k.shape[1:] == (17, 2) and len(k) >= 1


def test_missing_files_give_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_models.py"):
        RTMLibPose(tmp_path, "lightweight", "cpu")


def test_batched_keypoints_match_rtmlib_per_box_loop(tmp_path):
    """Our batched RTMPose call (one ONNX run for many people) must equal rtmlib's per-box loop."""
    from ceapp.stub_onnx import rtmpose_stub, yolox_stub
    from ceapp.pose import model_files
    files = model_files(tmp_path, "lightweight")
    yolox_stub(files["det"], (416, 416), [(10 + 40 * i, 50, 40 + 40 * i, 200, 0.9) for i in range(7)])
    rtmpose_stub(files["pose"])
    pose = RTMLibPose(tmp_path, "lightweight", "cpu")
    k, s = pose(IMG)
    assert k.shape == (7, 17, 2) and pose._batch_ok is True
    boxes = pose._detect(IMG, False)
    k_ref, s_ref = pose._pose(IMG, bboxes=list(boxes))
    assert np.allclose(np.asarray(k_ref).reshape(-1, 17, 2), k, atol=1e-3)


def test_low_score_detection_is_dropped(tmp_path):
    """The real RTMO file returns one low-score box on an empty frame (CI run): it must not become a person."""
    from ceapp.pose import model_files
    from ceapp.stub_onnx import rtmo_stub
    rtmo_stub(model_files(tmp_path, "crowded")["pose"], people_model_px=(), extra_low_score_box=True)
    k, s = RTMLibPose(tmp_path, "crowded", "cpu")(IMG)
    assert len(k) == 0
    rtmo_stub(model_files(tmp_path, "crowded")["pose"], extra_low_score_box=True)
    k, s = RTMLibPose(tmp_path, "crowded", "cpu")(IMG)
    assert len(k) == 1 and np.allclose(s, 0.9)
