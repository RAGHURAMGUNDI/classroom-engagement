"""Tiny stand-in ONNX models with the SAME inputs/outputs as the real checkpoints.

Used only by tests and by verify_pose_backend.py --contract-only. They return
fixed, known outputs, so we can check that our code and rtmlib decode boxes and
keypoints back to the right image pixels. They say NOTHING about how well the
real RTMPose / RTMO models detect people: that needs the real files
(verify_pose_backend.py on the Mac).

Interfaces copied from the released ONNX SDK files:
- YOLOX (with NMS):  input (1,3,H,W)       -> dets (1,N,5)  [x0,y0,x1,y1,score] in model-input pixels
- RTMPose SimCC:     input (1,3,256,192)   -> simcc_x (1,17,384), simcc_y (1,17,512)  (split ratio 2.0)
- RTMO:              input (1,3,640,640)   -> dets (1,N,5), keypoints (1,N,17,3)
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np


def _const_model(input_shape, outputs, path: Path, dynamic_batch: bool = False):
    """A graph whose outputs are fixed arrays (plus 0 x mean(input), so the input is used).
    dynamic_batch: first input dim is 'batch' and every output is repeated per batch item
    (like the released RTMPose files, which accept many crops at once)."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    nodes, inits, outs = [], [], []
    shape = ["batch"] + list(input_shape[1:]) if dynamic_batch else list(input_shape)
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)
    inits.append(numpy_helper.from_array(np.array(0.0, np.float32), "zero"))
    if dynamic_batch:
        nodes.append(helper.make_node("ReduceMean", ["input"], ["m4"], axes=[1, 2, 3], keepdims=1))  # (B,1,1,1)
        inits.append(numpy_helper.from_array(np.array([-1, 1, 1], np.int64), "shp"))
        nodes.append(helper.make_node("Reshape", ["m4", "shp"], ["m"]))                            # (B,1,1)
    else:
        nodes.append(helper.make_node("ReduceMean", ["input"], ["m"], keepdims=0))                 # scalar
    nodes.append(helper.make_node("Mul", ["m", "zero"], ["z"]))
    for name, arr in outputs:
        arr = np.asarray(arr, np.float32)
        inits.append(numpy_helper.from_array(arr, f"{name}_c"))
        nodes.append(helper.make_node("Add", [f"{name}_c", "z"], [name]))
        oshape = ["batch"] + list(arr.shape[1:]) if dynamic_batch else list(arr.shape)
        outs.append(helper.make_tensor_value_info(name, TensorProto.FLOAT, oshape))
    graph = helper.make_graph(nodes, "stub", [inp], outs, initializer=inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(path))


def yolox_stub(path: Path, input_hw=(416, 416), boxes_model_px: Sequence = ((100, 80, 180, 300, 0.9),)):
    dets = np.array(boxes_model_px, np.float32)[None]
    _const_model((1, 3, *input_hw), [("dets", dets)], path)


# Where each keypoint peaks inside the 192x256 RTMPose crop (x, y). Nose high,
# shoulders lower, so a swapped x/y or flipped axis is caught by the tests.
CROP_KPTS = np.array([[96, 60]] + [[96, 128]] * 16, np.float32)
CROP_KPTS[5], CROP_KPTS[6] = (126, 110), (66, 110)   # left shoulder on image right (person faces camera)


def rtmpose_stub(path: Path, peak: float = 0.9):
    sx = np.zeros((1, 17, 384), np.float32)
    sy = np.zeros((1, 17, 512), np.float32)
    for j, (x, y) in enumerate(CROP_KPTS):
        sx[0, j, int(x * 2)] = peak
        sy[0, j, int(y * 2)] = peak
    _const_model((1, 3, 256, 192), [("simcc_x", sx), ("simcc_y", sy)], path, dynamic_batch=True)


def rtmo_stub(path: Path, people_model_px: Sequence = ((200, 150, 280, 400),), score: float = 0.9,
              extra_low_score_box: bool = False):
    """extra_low_score_box: also return a spurious box with keypoint scores 0.05, like the
    real RTMO checkpoint does on an empty frame."""
    dets, kps = [], []
    if extra_low_score_box:
        dets.append([10, 10, 60, 120, 0.31])
        kps.append(np.tile([35.0, 60.0, 0.05], (17, 1)).astype(np.float32))
    for x0, y0, x1, y1 in people_model_px:
        dets.append([x0, y0, x1, y1, score])
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        k = np.tile([cx, cy, score], (17, 1)).astype(np.float32)
        k[0, 1] = y0 + 0.1 * (y1 - y0)          # nose near the top
        kps.append(k)
    _const_model((1, 3, 640, 640), [("dets", np.array(dets, np.float32)[None]),
                                     ("keypoints", np.array(kps, np.float32)[None])], path)


def write_preset(models_dir: Path, preset: str) -> None:
    """Write stub files where the real ones would go (models/<preset>/...)."""
    from .pose import PRESETS, model_files
    spec, files = PRESETS[preset], model_files(models_dir, preset)
    if spec["kind"] == "two_stage":
        yolox_stub(files["det"], spec["det_input"][::-1])
        rtmpose_stub(files["pose"])
    else:
        rtmo_stub(files["pose"])
