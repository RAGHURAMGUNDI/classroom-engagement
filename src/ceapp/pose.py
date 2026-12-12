"""Pose estimation backends.

Both backends return the same thing for one frame:
    keypoints: array (people, 17, 2) in pixels, COCO-17 order
    scores:    array (people, 17) confidence per point

COCO-17 order: 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear,
5 left shoulder, 6 right shoulder, 7 left elbow, 8 right elbow,
9 left wrist, 10 right wrist, 11 left hip, 12 right hip, 13-16 knees/ankles.

Backends:
- RTMLibPose: real models (RTMPose / RTMO from OpenMMLab; see docs/licences.md) run
  locally with ONNX Runtime. Model files are downloaded once by
  download_models.py and then loaded from the local models/ folder.
- SyntheticPose (in simulate.py): simulated classroom for tests, validation
  and demos. It does not look at the frame at all. Never use it for research results.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

BASE = "https://download.openmmlab.com/mmpose/v1/projects"

# Model files for each preset. Code Apache-2.0 (OpenMMLab); the weights carry training-data terms,
# some non-commercial: see docs/licences.md.
PRESETS: Dict[str, Dict] = {
    "lightweight": {
        "kind": "two_stage",
        "det_url": f"{BASE}/rtmposev1/onnx_sdk/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
        "det_input": (416, 416),
        "pose_url": f"{BASE}/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
        "pose_input": (192, 256),
    },
    "balanced": {
        "kind": "two_stage",
        "det_url": f"{BASE}/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        "det_input": (640, 640),
        "pose_url": f"{BASE}/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
        "pose_input": (192, 256),
    },
    "crowded": {
        "kind": "one_stage",
        "pose_url": f"{BASE}/rtmo/onnx_sdk/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip",
        "pose_input": (640, 640),
    },
}

Pose = Tuple[np.ndarray, np.ndarray]


def model_files(models_dir: Path, preset: str) -> Dict[str, Path]:
    folder = models_dir / preset
    files = {"pose": folder / "pose.onnx"}
    if PRESETS[preset]["kind"] == "two_stage":
        files["det"] = folder / "det.onnx"
    return files


class RTMLibPose:
    """Real multi-person pose estimation, fully local."""

    def __init__(self, models_dir: Path, preset: str = "lightweight", device: str = "cpu"):
        if preset not in PRESETS:
            raise ValueError(f"Unknown preset '{preset}'. Choose from {list(PRESETS)}")
        files = model_files(models_dir, preset)
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            raise FileNotFoundError(
                "Model files not found:\n  " + "\n  ".join(missing)
                + f"\nRun once (needs internet):  python download_models.py --preset {preset}"
            )
        spec = PRESETS[preset]
        self.name = f"rtmlib/{preset}"
        self.device = device
        if spec["kind"] == "one_stage":
            from rtmlib import RTMO
            self._one_stage = True
            self._pose = RTMO(str(files["pose"]), model_input_size=spec["pose_input"],
                              backend="onnxruntime", device=device)
        else:
            from rtmlib import YOLOX, RTMPose
            self._one_stage = False
            self._det = YOLOX(str(files["det"]), model_input_size=spec["det_input"],
                              backend="onnxruntime", device=device)
            self._pose = RTMPose(str(files["pose"]), model_input_size=spec["pose_input"],
                                 backend="onnxruntime", device=device)

    def _detect(self, img: np.ndarray, tiles: bool) -> np.ndarray:
        """Person boxes (N, 4). With tiles=True, detect on overlapping tiles and merge (F9)."""
        from .research.sampling import nms, tile_grid

        if not tiles:
            boxes = self._det(img)
            return np.zeros((0, 4)) if boxes is None or len(boxes) == 0 else np.asarray(boxes)[:, :4]
        found = []
        for x0, y0, x1, y1 in tile_grid(img.shape[0], img.shape[1], n=2, overlap=0.2):
            b = self._det(img[y0:y1, x0:x1])
            if b is None or len(b) == 0:
                continue
            b = np.asarray(b, float)[:, :4] + np.array([x0, y0, x0, y0])
            area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
            found.append(np.hstack([b, area[:, None]]))  # area as a stand-in score: prefer whole boxes
        if not found:
            return np.zeros((0, 4))
        return nms(np.vstack(found), 0.5)[:, :4]

    def __call__(self, frame: np.ndarray, t: float = 0.0, cam: int = 0, scale: float = 1.0,
                 tiles: bool = False) -> Pose:
        import cv2

        img = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self._one_stage:
            kps, scores = self._pose(img)
        else:
            boxes = self._detect(img, tiles)
            if len(boxes) == 0:
                return np.zeros((0, 17, 2)), np.zeros((0, 17))
            kps, scores = self._pose(img, bboxes=list(boxes))
        kps = np.asarray(kps, dtype=float).reshape(-1, 17, 2) / scale  # back to full-resolution pixels
        scores = np.asarray(scores, dtype=float).reshape(-1, 17)
        return kps, scores


def build_pose(cfg: Dict, models_dir: Path, sim=None):
    backend = cfg["model"]["backend"]
    if backend == "synthetic":
        from .simulate import SyntheticPose
        return SyntheticPose(sim)
    if backend == "rtmlib":
        return RTMLibPose(models_dir, cfg["model"]["preset"], cfg["model"]["device"])
    raise ValueError(f"Unknown model.backend '{backend}'")
