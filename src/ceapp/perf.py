"""CPU performance check: how long each step of one analysed frame takes.

    python profile_cpu.py                      # stand-in crowds of 1, 10, 30 and 45 people
    python profile_cpu.py --video lecture.mp4  # real frames from a local video file

Steps timed for every frame (milliseconds):
    resize, detector_prepare / _model / _decode, keypoints_prepare / _model / _decode,
    one_stage_model (RTMO, "crowded" preset, instead of detector + keypoints),
    process (features, tracking and the per-minute counts in SessionProcessor).

Nothing is saved except the numbers (a JSON file if --out is given). Frames stay in memory.
The stand-in crowd is one public-domain photo (scikit-image's NASA "astronaut") repeated in
a grid, so the detector and keypoint model get a known number of real upper bodies. It is
a TIMING input only and says nothing about accuracy in a classroom.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np

STEPS = ["resize", "detector_prepare", "detector_model", "detector_decode",
         "keypoints_prepare", "keypoints_model", "keypoints_decode", "one_stage_model", "process"]


def crowd_frame(people: int, size=(720, 1280), photo: Optional[np.ndarray] = None) -> np.ndarray:
    """A frame with `people` copies of one photo of a person in a grid (grey background)."""
    import cv2
    if photo is None:
        from skimage import data  # public-domain NASA photo bundled with scikit-image
        photo = data.astronaut()[:, :, ::-1]
    h, w = size
    img = np.full((h, w, 3), 110, np.uint8)
    if people <= 0:
        return img
    cols = max(1, int(np.ceil(np.sqrt(people * w / h))))
    rows = int(np.ceil(people / cols))
    cw, ch = w // cols, h // rows
    side = max(8, min(cw, ch) - 6)
    tile = cv2.resize(photo, (side, side), interpolation=cv2.INTER_AREA)
    for i in range(people):
        r, c = divmod(i, cols)
        y, x = r * ch + (ch - side) // 2, c * cw + (cw - side) // 2
        img[y:y + side, x:x + side] = tile
    return img


def video_frames(path: Path, limit: int, every: int = 12) -> List[np.ndarray]:
    import cv2
    cap = cv2.VideoCapture(str(path))
    out, i = [], 0
    while len(out) < limit:
        ok, fr = cap.read()
        if not ok:
            break
        if i % every == 0:
            out.append(fr)
        i += 1
    cap.release()
    if not out:
        raise SystemExit(f"Could not read frames from {path}")
    return out


def _processor(cfg):
    from . import storage
    from .pipeline import SessionProcessor, camera_specs
    con = storage.connect(Path(":memory:"))
    sid = storage.start_session(con, "profile", "file", "profile", "cpu", {})
    return SessionProcessor(cfg, con, sid, camera_specs(cfg))


def profile_frames(pose, proc, frames: Iterable[np.ndarray], repeats: int = 5,
                   warmup: int = 2, fps: float = 2.0) -> Dict:
    """Median milliseconds per step over `repeats` passes of each frame."""
    frames = list(frames)
    per_step: Dict[str, List[float]] = {s: [] for s in STEPS}
    totals, people = [], []
    t_video = 0.0
    for fr in frames[:1] * warmup:
        pose(fr)
    for _ in range(repeats):
        for fr in frames:
            t0 = time.perf_counter()
            k, s = pose(fr)
            t1 = time.perf_counter()
            proc.process(t_video, [(k, s)], [fr.shape[:2]], (t1 - t0) * 1000)
            t2 = time.perf_counter()
            t_video += 1.0 / fps
            stage = dict(getattr(pose, "stage_ms", {}))
            stage["process"] = (t2 - t1) * 1000
            for name in STEPS:
                per_step[name].append(stage.get(name, 0.0))
            totals.append((t2 - t0) * 1000)
            people.append(len(k))
    med = {k: round(statistics.median(v), 2) for k, v in per_step.items()}
    total = round(statistics.median(totals), 2)
    slowest = max(med, key=med.get)
    return {"frames": len(frames) * repeats, "people_found_median": int(statistics.median(people)),
            "total_ms_median": total, "total_ms_p95": round(float(np.percentile(totals, 95)), 2),
            "steps_ms_median": med, "slowest_step": slowest,
            "max_frames_per_s": round(1000.0 / total, 2) if total > 0 else None}


def _thread_value(x: str):
    x = x.strip()
    return int(x) if x.isdigit() else x


def machine_info() -> Dict:
    import onnxruntime as ort
    import cv2
    return {"python": platform.python_version(), "machine": platform.machine(),
            "processor": platform.processor() or _cpu_name(), "cpu_count": os.cpu_count(),
            "onnxruntime": ort.__version__, "opencv": cv2.__version__, "opencv_threads": cv2.getNumThreads()}


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return ""


def print_table(rows: List[Dict]) -> None:
    head = f"{'input':<14}{'found':>6}{'total ms':>10}" + "".join(f"{s[:13]:>14}" for s in STEPS)
    print(head)
    for r in rows:
        m = r["steps_ms_median"]
        print(f"{r['input']:<14}{r['people_found_median']:>6}{r['total_ms_median']:>10.1f}"
              + "".join(f"{m[s]:>14.1f}" for s in STEPS))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Time each step of the analysis on this computer's CPU.")
    ap.add_argument("--config", default=None, help="config file (default config.yaml)")
    ap.add_argument("--preset", default=None, help="model preset to time (default: the config's)")
    ap.add_argument("--people", default="1,10,30,45", help="stand-in crowd sizes, comma-separated")
    ap.add_argument("--video", default=None, help="time real frames from this local video instead")
    ap.add_argument("--threads", default=None,
                    help="compare model.cpu_threads settings, e.g. default,all or 1,2,4 (default: the config's)")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", default=None, help="write the numbers to this JSON file")
    a = ap.parse_args(argv)

    from .config import load_config, project_path
    from .pose import build_pose
    cfg = load_config(a.config) if a.config else load_config()
    cfg["model"]["backend"] = "rtmlib"
    if a.preset:
        cfg["model"]["preset"] = a.preset
    cfg["model"]["device"] = "cpu"
    settings = ([_thread_value(x) for x in a.threads.split(",")] if a.threads
                else [cfg["model"].get("cpu_threads", "all")])
    frames = video_frames(Path(a.video), limit=10) if a.video else None
    crowds = [int(x) for x in a.people.split(",") if x.strip()]
    rows = []
    print(f"Preset {cfg['model']['preset']} on {_cpu_name() or platform.machine()} ({os.cpu_count()} CPUs)")
    for th in settings:
        cfg["model"]["cpu_threads"] = th
        try:
            pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]))
        except FileNotFoundError as e:
            print(e)
            return 2
        block = []
        inputs = [("video", frames, None)] if frames is not None else [(f"crowd {n}", [crowd_frame(n)], n) for n in crowds]
        for name, frs, n in inputs:
            r = profile_frames(pose, _processor(cfg), frs, a.repeats)
            r.update(input=name, cpu_threads=th, threads_used=pose.cpu_threads)
            if n is not None:
                r["people_in_frame"] = n
            block.append(r)
        print(f"\nmodel.cpu_threads = {th!r} ({pose.cpu_threads or 'ONNX Runtime default'} threads)")
        print_table(block)
        rows.extend(block)
    result = {"preset": cfg["model"]["preset"], "machine": machine_info(), "results": rows,
              "note": "median ms per analysed frame, one camera; stand-in crowd = repeated public-domain photo"}
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=2))
        print(f"Saved numbers to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
