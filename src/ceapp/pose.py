"""Pose estimation backends.

Both backends return the same thing for one frame:
    keypoints: array (people, 17, 2) in pixels, COCO-17 order
    scores:    array (people, 17) confidence per point

COCO-17 order: 0 nose, 1 left eye, 2 right eye, 3 left ear, 4 right ear,
5 left shoulder, 6 right shoulder, 7 left elbow, 8 right elbow,
9 left wrist, 10 right wrist, 11 left hip, 12 right hip, 13-16 knees/ankles.

Backends:
- RTMLibPose: real models (RTMPose / RTMO from OpenMMLab, Apache-2.0) run
  locally with ONNX Runtime. Model files are downloaded once by
  download_models.py and then loaded from the local models/ folder.
- SyntheticPose: simulated classroom for tests and dashboard demos. It does
  not look at the frame at all. Never use it for research results.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

BASE = "https://download.openmmlab.com/mmpose/v1/projects"

# Model files for each preset. All Apache-2.0 licensed (RTMPose, RTMO, YOLOX).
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

    def __call__(self, frame: np.ndarray) -> Pose:
        if self._one_stage:
            kps, scores = self._pose(frame)
        else:
            boxes = self._det(frame)
            if boxes is None or len(boxes) == 0:
                return np.zeros((0, 17, 2)), np.zeros((0, 17))
            kps, scores = self._pose(frame, bboxes=boxes)
        kps = np.asarray(kps, dtype=float).reshape(-1, 17, 2)
        scores = np.asarray(scores, dtype=float).reshape(-1, 17)
        return kps, scores


class SyntheticPose:
    """Simulated classroom for testing. Produces plausible keypoints over time.

    Students sit in rows (back rows appear higher and smaller). Each one moves
    between: looking at the board, looking down (writing), turned to a
    neighbour, and occasionally raising a hand. Every few minutes a "slide
    change" makes many students look up together, so synchrony can be tested.
    """

    name = "synthetic"
    device = "cpu"

    def __init__(self, n_students: int = 30, width: int = 1280, height: int = 720, seed: int = 7):
        self.rng = np.random.default_rng(seed)
        self.w, self.h = width, height
        self.students: List[Dict] = []
        rows = 4
        per_row = math.ceil(n_students / rows)
        for i in range(n_students):
            row, col = divmod(i, per_row)
            scale = 0.55 + 0.25 * row          # front rows bigger
            y = 0.22 + 0.19 * row              # back rows higher in the image
            x = (col + 0.5) / per_row
            self.students.append({
                "x": x * width, "y": y * height, "sw": 70 * scale, "row": row,
                "state": "board", "until": 0.0, "hand_until": -1.0,
                "attn": self.rng.uniform(0.35, 0.85),
            })
        self.next_slide = 120.0

    def _pick_state(self, s: Dict, t: float) -> None:
        r = self.rng.random()
        if r < s["attn"]:
            s["state"] = "board"
        elif r < s["attn"] + (1 - s["attn"]) * 0.6:
            s["state"] = "down"
        else:
            s["state"] = "turned"
        s["until"] = t + self.rng.uniform(5, 40)

    def __call__(self, frame: np.ndarray, t: float = 0.0) -> Pose:
        if t >= self.next_slide:
            # Class-wide moment: many students start writing together, then
            # ~40 s later look back up at the board (tests synchrony).
            for s in self.students:
                if self.rng.random() < 0.75:
                    s["state"], s["until"] = "down", t + self.rng.uniform(35, 45)
            self.next_slide = t + self.rng.uniform(150, 300)
        kps_all, sc_all = [], []
        for s in self.students:
            if t >= s["until"]:
                self._pick_state(s, t)
            if s["hand_until"] < t and self.rng.random() < 0.0008:
                s["hand_until"] = t + self.rng.uniform(1.5, 5)
            if self.rng.random() < 0.03 + 0.03 * s["row"]:  # missed detection, worse at back
                continue
            k, c = self._skeleton(s, t)
            kps_all.append(k)
            sc_all.append(c)
        if not kps_all:
            return np.zeros((0, 17, 2)), np.zeros((0, 17))
        return np.array(kps_all), np.array(sc_all)

    def _skeleton(self, s: Dict, t: float):
        sw, x, y = s["sw"], s["x"], s["y"]
        jit = lambda: self.rng.normal(0, 0.03 * sw)
        k = np.zeros((17, 2))
        ls, rs = (x + sw / 2, y), (x - sw / 2, y)
        k[5], k[6] = ls, rs
        head_up = s["state"] != "down"
        nose_y = y - (0.75 if head_up else 0.15) * sw
        yaw = 0.0 if s["state"] != "turned" else 0.35 * sw
        k[0] = (x + yaw, nose_y)
        k[1] = (x + yaw + 0.12 * sw, nose_y - 0.08 * sw)
        k[2] = (x + yaw - 0.12 * sw, nose_y - 0.08 * sw)
        k[3] = (x + 0.33 * sw, nose_y)
        k[4] = (x - 0.33 * sw, nose_y)
        k[7], k[8] = (x + 0.6 * sw, y + 0.6 * sw), (x - 0.6 * sw, y + 0.6 * sw)
        k[9], k[10] = (x + 0.35 * sw, y + 0.9 * sw), (x - 0.35 * sw, y + 0.9 * sw)
        if s["hand_until"] >= t:
            k[8] = (x - 0.6 * sw, y - 0.5 * sw)
            k[10] = (x - 0.6 * sw, y - 1.4 * sw)
        k[11], k[12] = (x + 0.4 * sw, y + 1.5 * sw), (x - 0.4 * sw, y + 1.5 * sw)
        k[13:] = (x, y + 2.5 * sw)
        k += np.array([[jit(), jit()] for _ in range(17)])
        c = np.full(17, float(np.clip(0.9 - 0.08 * s["row"], 0.3, 0.95)))  # back rows less sure
        c[13:] = 0.1                       # legs hidden by desks
        if s["row"] > 0:
            c[11:13] = 0.2                 # hips hidden except front row
        if s["state"] == "turned":
            c[3] = 0.2                     # far ear hidden when turned
        return k, c


def build_pose(cfg: Dict, models_dir: Path):
    backend = cfg["model"]["backend"]
    if backend == "synthetic":
        return SyntheticPose()
    if backend == "rtmlib":
        return RTMLibPose(models_dir, cfg["model"]["preset"], cfg["model"]["device"])
    raise ValueError(f"Unknown model.backend '{backend}'")
