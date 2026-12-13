"""Shared helpers for the real-footage benchmarks: hardware report, resource sampling, matching."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np


def hardware_report() -> Dict:
    import psutil
    info = {"platform": platform.platform(), "python": platform.python_version(),
            "machine": platform.machine(), "logical_cpus": os.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1e9, 1)}
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True, timeout=10).stdout
        for line in out.splitlines():
            if line.startswith("Model name"):
                info["cpu_model"] = line.split(":", 1)[1].strip()
    except Exception:
        pass
    if "cpu_model" not in info:
        try:
            info["cpu_model"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                               text=True, timeout=10).stdout.strip()
        except Exception:
            info["cpu_model"] = platform.processor()
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=10)
        info["gpu"] = out.stdout.strip() or "none"
    except Exception:
        info["gpu"] = "none (no nvidia-smi)"
    for mod in ("onnxruntime", "rtmlib", "cv2", "numpy"):
        try:
            m = __import__(mod)
            info[f"{mod}_version"] = getattr(m, "__version__", "?")
        except Exception:
            info[f"{mod}_version"] = "not installed"
    try:
        import onnxruntime as ort
        info["onnxruntime_providers"] = ort.get_available_providers()
    except Exception:
        pass
    return info


class ResourceSampler:
    """Samples this process's CPU % (of one core), system CPU %, RSS memory and (if present)
    NVIDIA GPU utilisation/memory, every `interval` seconds, in a background thread."""

    def __init__(self, interval: float = 0.5):
        import psutil
        self.proc = psutil.Process()
        self.interval = interval
        self.samples: List[Dict] = []
        self._stop = threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _gpu(self):
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=2).stdout.strip().splitlines()
            u, m = out[0].split(",")
            return float(u), float(m)
        except Exception:
            return None, None

    def _loop(self):
        import psutil
        self.proc.cpu_percent(None)
        psutil.cpu_percent(None)
        while not self._stop.wait(self.interval):
            g, gm = self._gpu()
            self.samples.append({"t": time.time(), "proc_cpu_pct": self.proc.cpu_percent(None),
                                 "sys_cpu_pct": psutil.cpu_percent(None),
                                 "rss_mb": self.proc.memory_info().rss / 1e6, "gpu_pct": g, "gpu_mem_mb": gm})

    def __enter__(self):
        self._t.start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self._t.join(timeout=5)

    def summary(self) -> Dict:
        if not self.samples:
            return {}
        def stat(k):
            v = [s[k] for s in self.samples if s[k] is not None]
            return (round(float(np.mean(v)), 1), round(float(np.max(v)), 1)) if v else (None, None)
        out = {"n_samples": len(self.samples)}
        for k in ("proc_cpu_pct", "sys_cpu_pct", "rss_mb", "gpu_pct", "gpu_mem_mb"):
            m, mx = stat(k)
            out[f"{k}_mean"], out[f"{k}_max"] = m, mx
        return out


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def greedy_match(scores: np.ndarray, thresh: float, larger_is_better: bool = True) -> List[Tuple[int, int]]:
    """One-to-one matching of rows (predictions) to columns (ground truth), best pairs first."""
    if scores.size == 0:
        return []
    idx = np.argwhere(scores >= thresh) if larger_is_better else np.argwhere(scores <= thresh)
    vals = scores[idx[:, 0], idx[:, 1]]
    order = np.argsort(-vals if larger_is_better else vals)
    used_r, used_c, out = set(), set(), []
    for k in order:
        r, c = idx[k]
        if r in used_r or c in used_c:
            continue
        used_r.add(r); used_c.add(c); out.append((int(r), int(c)))
    return out


def prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4), "tp": tp, "fp": fp, "fn": fn}


def box_from_keypoints(k: np.ndarray, s: np.ndarray, conf: float = 0.3):
    """Full-body box from COCO-17 keypoints (the app keeps keypoints, not detector boxes).
    Extends above the head (keypoints stop at the eyes/ears) and slightly below the ankles."""
    m = s >= conf
    if m.sum() < 3:
        return None
    pts = k[m]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    h = max(y1 - y0, 1.0)
    w = max(x1 - x0, 1.0)
    return [float(x0 - 0.1 * w), float(y0 - 0.12 * h), float(x1 + 0.1 * w), float(y1 + 0.05 * h)]


def ground_point(k: np.ndarray, s: np.ndarray, box, conf: float = 0.3):
    """Image point where the person touches the floor: mid-ankle if both ankles are confident,
    otherwise the bottom centre of the box."""
    if s[15] >= conf and s[16] >= conf:
        return [float((k[15, 0] + k[16, 0]) / 2), float(max(k[15, 1], k[16, 1]))]
    return [float((box[0] + box[2]) / 2), float(box[3])]


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
