"""The main loop: video -> pose -> features -> per-minute class indicators -> SQLite.

Frames live only in memory. Nothing visual is ever written to disk.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, Optional, Tuple
from urllib.parse import urlparse

import numpy as np

from . import privacy, storage
from .aggregate import MinuteAggregator
from .config import project_path
from .features import movement, person_features
from .pose import build_pose
from .tracking import Tracker

try:
    import psutil
except ImportError:  # optional
    psutil = None


# ---------------------------------------------------------------- video input

def open_source(src) -> Tuple[Iterator[Tuple[float, np.ndarray]], str]:
    """Yield (timestamp_seconds, frame). Returns (iterator, kind)."""
    import cv2

    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        cap, kind = cv2.VideoCapture(int(src)), "webcam"
    elif isinstance(src, str) and src.lower().startswith(("rtsp://", "http://", "https://")):
        cap, kind = cv2.VideoCapture(src), "stream"
    else:
        path = project_path(str(src))
        if not path.exists():
            raise FileNotFoundError(f"Video not found: {path}")
        cap, kind = cv2.VideoCapture(str(path)), "file"
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {src}")
    return _frames(cap, kind), kind


def _frames(cap, kind: str):
    import cv2

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idx, start = 0, time.time()
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Files use video time (so results do not depend on laptop speed);
            # live sources use the wall clock.
            t = idx / src_fps if kind == "file" else time.time() - start
            idx += 1
            yield t, frame
    finally:
        cap.release()


def synthetic_source(minutes: float, fps: float = 2.0, size=(720, 1280)):
    """Blank frames at fixed timestamps. Only for demos/tests with SyntheticPose."""
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    n = int(minutes * 60 * fps)
    for i in range(n):
        yield i / fps, frame


# ------------------------------------------------------------- system health

def _gpu_util() -> Optional[float]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        vals = [float(v) for v in out.split() if v.strip()]
        return round(sum(vals) / len(vals), 1) if vals else None
    except Exception:
        return None


def _health() -> Dict[str, Optional[float]]:
    if psutil is None:
        return {"cpu_pct": None, "mem_mb": None, "gpu_pct": _gpu_util()}
    proc = psutil.Process(os.getpid())
    return {"cpu_pct": psutil.cpu_percent(interval=None),
            "mem_mb": round(proc.memory_info().rss / 1e6, 1),
            "gpu_pct": _gpu_util()}


# ------------------------------------------------------------------ main loop

def run(cfg: Dict, frames=None, source_kind: Optional[str] = None, preview: bool = False,
        quiet: bool = False) -> int:
    """Process a source and return the new session id."""
    src = cfg["source"]["input"]
    if cfg["privacy"]["block_network"]:
        allowed = []
        if isinstance(src, str) and "://" in src:
            host = urlparse(src).hostname
            if host:
                allowed.append(host)  # an approved IP camera only
        privacy.enable(allowed)

    pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]))
    if frames is None:
        frames, source_kind = open_source(src)

    con = storage.connect(project_path(cfg["storage"]["database"]))
    purged = storage.purge_older_than(con, cfg["privacy"].get("retention_days"))
    if purged and not quiet:
        print(f"Retention policy: deleted {purged} old session(s).")
    sid = storage.start_session(con, cfg["source"]["label"], source_kind or "unknown",
                                pose.name, pose.device,
                                {"features": cfg["features"], "zones": cfg["zones"],
                                 "min_group_size": cfg["privacy"]["min_group_size"],
                                 "process_fps": cfg["source"]["process_fps"]})

    tracker, agg = Tracker(cfg), MinuteAggregator(cfg)
    step = 1.0 / float(cfg["source"]["process_fps"])
    max_min = cfg["source"].get("max_minutes")
    next_t, minute, minute_wall, processed = 0.0, 0, time.perf_counter(), 0
    if psutil:
        psutil.cpu_percent(interval=None)

    def flush(m):
        nonlocal minute_wall, processed
        data = agg.flush()
        wall = time.perf_counter() - minute_wall
        data["class"]["fps"] = round(processed / wall, 2) if wall > 0 else None
        data["class"].update(_health())
        storage.save_minute(con, sid, m, data)
        if not quiet:
            c = data["class"]
            msg = "insufficient data" if c["insufficient"] else (
                f"facing front {c['facing_front_pct']}% | head up {c['head_up_pct']}% | "
                f"hands {c['hand_raises']}")
            print(f"minute {m:>3}: people {c['people_mean']:>5} | {msg} | {c['fps']} fps")
        minute_wall, processed = time.perf_counter(), 0

    try:
        for t, frame in frames:
            if t + 1e-9 < next_t:
                continue  # skip frames to keep to process_fps
            next_t = t + step
            if max_min and t >= max_min * 60:
                break
            while t >= (minute + 1) * 60:
                flush(minute)
                minute += 1

            t0 = time.perf_counter()
            kps, scores = pose(frame, t) if pose.name == "synthetic" else pose(frame)
            latency_ms = (time.perf_counter() - t0) * 1000

            people = [p for p in (person_features(k, s, cfg) for k, s in zip(kps, scores)) if p]
            states, hand_events = [], 0
            for tr, prev, dt in tracker.update(people, t):
                hand = tracker.hand_raise_event(tr, t)
                hand_events += hand
                head_up = Tracker.smoothed(tr, 2)
                states.append({
                    "tid": tr.tid,  # temporary, in memory only
                    "y": float(tr.last.center[1]),
                    "facing_front": Tracker.smoothed(tr, 1),
                    "head_up": head_up,
                    "looking_down": None if head_up is None else (not head_up),
                    "upright": Tracker.smoothed(tr, 3),
                    "movement": movement(prev, tr.last, dt) if prev is not None else None,
                    "hand_event": int(hand),
                    "head_changed": tracker.head_changed(tr, t),
                    "conf": tr.last.conf_mean,
                    "missing": tr.last.missing_share,
                })
            agg.add_frame(t, states, hand_events, frame.shape[0], latency_ms)
            processed += 1

            if preview:
                _show_preview(frame, kps, scores, cfg)
            del frame  # frames are never kept or saved
    except KeyboardInterrupt:
        if not quiet:
            print("\nStopped by user. Saving the last minute...")
    finally:
        if agg.frames:
            flush(minute)
        storage.end_session(con, sid)
        tracker.reset()
        con.close()
        if preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
    return sid


def _show_preview(frame, kps, scores, cfg) -> None:
    """Live debug window on your own screen. Shown only, never saved."""
    import cv2

    img = frame.copy()
    thr = cfg["features"]["keypoint_conf"]
    for k, s in zip(kps, scores):
        for (x, y), c in zip(k[:11], s[:11]):
            if c >= thr:
                cv2.circle(img, (int(x), int(y)), 3, (0, 200, 255), -1)
    cv2.imshow("Preview (not saved) - press q to stop", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise KeyboardInterrupt
