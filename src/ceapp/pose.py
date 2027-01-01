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

import time
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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

    def __init__(self, models_dir: Path, preset: str = "lightweight", device: str = "cpu",
                 min_person_score: float = 0.3, cpu_threads="all"):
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
        self.device_notes: List[str] = []
        # RTMO (checked on the real checkpoint) returns one low-score box even on an empty
        # frame; people whose mean upper-body keypoint score is below this are dropped.
        self.min_person_score = float(min_person_score)
        self.batch_size = 32
        self._batch_ok: Optional[bool] = None
        # Milliseconds spent in each step of the LAST call (see profile_cpu.py). Numbers only.
        self.stage_ms: Dict[str, float] = {}
        self.cpu_threads = resolve_cpu_threads(cpu_threads)
        if spec["kind"] == "one_stage":
            from rtmlib import RTMO
            self._one_stage = True
            mk_pose = lambda dev: RTMO(str(files["pose"]), model_input_size=spec["pose_input"],
                                       backend="onnxruntime", device=dev)
            self._pose = self._with_fallback("pose", mk_pose, lambda m: m(np.zeros((480, 640, 3), np.uint8)))
        else:
            from rtmlib import YOLOX, RTMPose
            self._one_stage = False
            mk_det = lambda dev: YOLOX(str(files["det"]), model_input_size=spec["det_input"],
                                       backend="onnxruntime", device=dev)
            mk_pose = lambda dev: RTMPose(str(files["pose"]), model_input_size=spec["pose_input"],
                                          backend="onnxruntime", device=dev)
            self._det = self._with_fallback("detector", mk_det, lambda m: m(np.zeros((480, 640, 3), np.uint8)))
            self._pose = self._with_fallback("keypoints", mk_pose,
                                             lambda m: m(np.zeros((480, 640, 3), np.uint8), bboxes=[[0, 0, 100, 200]]))

    @contextmanager
    def _timed(self, stage: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.stage_ms[stage] = self.stage_ms.get(stage, 0.0) + (time.perf_counter() - t0) * 1000

    def _on_cpu_threads(self, model):
        """Re-open a CPU model's ONNX Runtime session with an explicit thread count.
        ONNX Runtime's default is one thread per PHYSICAL core, so on a laptop or VM with
        hyper-threading it leaves half the CPUs idle (measured: docs/PERFORMANCE_CPU.md)."""
        if self.cpu_threads is None or getattr(model, "backend", None) != "onnxruntime":
            return model
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.intra_op_num_threads = self.cpu_threads
        model.session = ort.InferenceSession(model.onnx_model, so, providers=["CPUExecutionProvider"])
        return model

    def _with_fallback(self, part: str, make, warmup):
        """Load a model on the requested device; if it fails to load or to run (e.g. the
        CoreML provider rejects the YOLOX/RTMO dynamic shapes), fall back to CPU and say so."""
        model = make(self.device)
        if self.device == "cpu":
            return self._on_cpu_threads(model)
        try:
            warmup(model)
            return model
        except Exception as e:  # provider-specific failure: CPU always works
            msg = f"{part}: {self.device} failed ({type(e).__name__}: {str(e)[:120]}); using cpu"
            self.device_notes.append(msg)
            print("WARNING " + msg)
            return self._on_cpu_threads(make("cpu"))

    def _keypoints(self, img: np.ndarray, boxes) -> Pose:
        """RTMPose on all boxes in batches (rtmlib runs one box at a time, so time grows
        linearly with people). Falls back to rtmlib's per-box loop if the model has a fixed
        batch size or anything differs."""
        boxes = [list(map(float, b[:4])) for b in boxes]
        if self._batch_ok is not False:
            try:
                k, s = self._keypoints_batched(img, boxes)
                if self._batch_ok is None:  # first call: check against the reference path once
                    k_ref, s_ref = self._pose(img, bboxes=boxes[:2])
                    self._batch_ok = bool(np.allclose(np.asarray(k_ref).reshape(-1, 17, 2), k[:2], atol=0.5))
                if self._batch_ok:
                    return k, s
            except Exception:
                self._batch_ok = False
        return self._pose(img, bboxes=boxes)

    def _keypoints_batched(self, img: np.ndarray, boxes) -> Pose:
        from rtmlib.tools.pose_estimation.post_processings import get_simcc_maximum
        from rtmlib.tools.pose_estimation.pre_processings import bbox_xyxy2cs, top_down_affine
        m = self._pose
        sess = m.session
        in_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]
        ks, ss = [], []
        for i in range(0, len(boxes), self.batch_size):
            chunk = boxes[i:i + self.batch_size]
            crops, centers, scales = [], [], []
            with self._timed("keypoints_prepare"):
                # Same crop as rtmlib's RTMPose.preprocess, but normalised once for the whole
                # batch in float32 (rtmlib normalises each crop in float64: 23 -> 10 ms for
                # 29 people, docs/PERFORMANCE_CPU.md). Values equal to ~1e-6.
                for b in chunk:
                    c, sc = bbox_xyxy2cs(np.asarray(b, float), padding=1.25)
                    crop, sc = top_down_affine(m.model_input_size, sc, c, img)
                    crops.append(crop)
                    centers.append(c)
                    scales.append(sc)
                x = np.stack(crops).astype(np.float32)
                if m.mean is not None:
                    x -= np.asarray(m.mean, np.float32)
                    x *= 1.0 / np.asarray(m.std, np.float32)
                x = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            with self._timed("keypoints_model"):
                simcc_x, simcc_y = sess.run(out_names, {in_name: x})[:2]
            with self._timed("keypoints_decode"):
                locs, vals = get_simcc_maximum(simcc_x, simcc_y)
                kp = locs / 2.0 / np.asarray(m.model_input_size, float)
                kp = kp * np.asarray(scales)[:, None, :] + np.asarray(centers)[:, None, :] - np.asarray(scales)[:, None, :] / 2
            ks.append(kp)
            ss.append(vals)
        return np.concatenate(ks), np.concatenate(ss)

    def _detect(self, img: np.ndarray, tiles: bool) -> np.ndarray:
        """Person boxes (N, 4). With tiles=True, detect on overlapping tiles and merge (F9)."""
        from .research.sampling import nms, tile_grid

        if not tiles:
            d = self._det
            with self._timed("detector_prepare"):
                x, ratio = d.preprocess(img)
            with self._timed("detector_model"):
                out = d.inference(x)[0]
            with self._timed("detector_decode"):
                boxes = d.postprocess(out, ratio)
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

    def _one_stage_tiled(self, img: np.ndarray) -> Pose:
        """RTMO on the full frame AND on 2x2 overlapping tiles (each tile is seen at a higher
        effective resolution, which helps small, distant people), merged by keypoint-box NMS.
        People cut by a tile border are usually kept from the full-frame pass."""
        from .research.sampling import nms, tile_grid
        ks, ss = [], []
        k, s = self._pose(img)
        ks.append(np.asarray(k, float).reshape(-1, 17, 2)); ss.append(np.asarray(s, float).reshape(-1, 17))
        for x0, y0, x1, y1 in tile_grid(img.shape[0], img.shape[1], n=2, overlap=0.2):
            k, s = self._pose(img[y0:y1, x0:x1])
            k = np.asarray(k, float).reshape(-1, 17, 2) + np.array([x0, y0])
            ks.append(k); ss.append(np.asarray(s, float).reshape(-1, 17))
        K, S = np.concatenate(ks), np.concatenate(ss)
        if len(K) == 0:
            return K, S
        boxes = []
        for i in range(len(K)):
            m = S[i] >= 0.3
            pts = K[i][m] if m.sum() >= 2 else K[i]
            boxes.append([*pts.min(0), *pts.max(0), float(S[i].mean()), i])
        B = np.asarray(boxes, float)
        kept = nms(B[:, :5].copy(), 0.5)
        idx = []
        for row in kept:                     # map kept boxes back to their person
            j = int(np.argmin(np.abs(B[:, :5] - row[:5]).sum(1)))
            idx.append(j)
        return K[idx], S[idx]

    def __call__(self, frame: np.ndarray, t: float = 0.0, cam: int = 0, scale: float = 1.0,
                 tiles: bool = False) -> Pose:
        import cv2

        self.stage_ms = {}
        with self._timed("resize"):
            img = frame if scale == 1.0 else cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self._one_stage:
            with self._timed("one_stage_model"):
                kps, scores = self._one_stage_tiled(img) if tiles else self._pose(img)
        else:
            with self._timed("detector_total"):
                boxes = self._detect(img, tiles)
            if len(boxes) == 0:
                return np.zeros((0, 17, 2)), np.zeros((0, 17))
            with self._timed("keypoints_total"):
                kps, scores = self._keypoints(img, list(boxes))
        kps = np.asarray(kps, dtype=float).reshape(-1, 17, 2) / scale  # back to full-resolution pixels
        scores = np.asarray(scores, dtype=float).reshape(-1, 17)
        return filter_people(kps, scores, self.min_person_score)


def resolve_cpu_threads(value) -> Optional[int]:
    """model.cpu_threads: "all" = every CPU this program may use, "default" (or null) = leave it
    to ONNX Runtime (one per physical core), or a whole number >= 1."""
    if value is None or value == "default":
        return None
    if value == "all":
        import os
        try:
            return max(1, len(os.sched_getaffinity(0)))
        except AttributeError:   # macOS / Windows
            return max(1, os.cpu_count() or 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"model.cpu_threads must be \"all\", \"default\" or a whole number >= 1 (got {value!r})")
    return int(value)


UPPER_BODY = list(range(11))  # nose, eyes, ears, shoulders, elbows, wrists


def filter_people(kps: np.ndarray, scores: np.ndarray, min_score: float) -> Pose:
    """Drop detections whose mean upper-body keypoint score is below min_score."""
    if len(kps) == 0:
        return kps, scores
    keep = scores[:, UPPER_BODY].mean(axis=1) >= min_score
    return kps[keep], scores[keep]


def build_pose(cfg: Dict, models_dir: Path, sim=None):
    backend = cfg["model"]["backend"]
    if backend == "synthetic":
        from .simulate import SyntheticPose
        return SyntheticPose(sim)
    if backend == "rtmlib":
        return RTMLibPose(models_dir, cfg["model"]["preset"], cfg["model"]["device"],
                          cfg["model"].get("min_person_score", 0.3), cfg["model"].get("cpu_threads", "all"))
    raise ValueError(f"Unknown model.backend '{backend}'")
