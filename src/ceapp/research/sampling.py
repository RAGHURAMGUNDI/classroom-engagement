"""F9: dynamic resolution and inference sampling.

Adaptive sampling (how often to analyse a frame)
- Keeps the pose model within a latency budget: if frames take too long, the
  analysis rate drops (never below min_fps).
- When the class changes quickly (large jump in the head-up share or in
  movement), it briefly analyses more often (up to max_fps) so fast
  collective events are not missed, then relaxes back to the base rate.

Dynamic resolution (how big a frame to analyse)
- If people are large in the image and frames are slow, the frame is shrunk
  (scale 0.5 or 0.75) before pose estimation; keypoints are scaled back.
- If many people are small (back rows) and there is time to spare, the
  person detector runs on overlapping tiles so small people are found;
  duplicate boxes from overlapping tiles are merged with non-maximum suppression.

The chosen rate, scale and tiling are recorded per minute so their effect on
data quality can be checked.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class AdaptiveSampler:
    def __init__(self, cfg: Dict):
        s = cfg.get("sampling", {})
        self.enabled = s.get("adaptive", True)
        self.base = float(cfg["source"]["process_fps"])
        self.min_fps = float(s.get("min_fps", 1))
        self.max_fps = float(s.get("max_fps", 6))
        self.budget_ms = float(s.get("latency_budget_ms", 400))
        self.boost = float(s.get("activity_boost", 0.15))
        self.fps = self.base
        self.lat_ewma: Optional[float] = None
        self.prev_share: Optional[float] = None
        self.history: List[float] = []

    def update(self, latency_ms: float, share: Optional[float], movement: Optional[float]) -> float:
        """Call after each analysed frame. Returns seconds until the next frame to analyse."""
        self.lat_ewma = latency_ms if self.lat_ewma is None else 0.7 * self.lat_ewma + 0.3 * latency_ms
        if self.enabled:
            # The fastest rate the hardware can keep up with, with 20% headroom.
            hw_max = 0.8 * 1000.0 / max(self.lat_ewma, 1e-3)
            target = self.base
            change = abs(share - self.prev_share) if (share is not None and self.prev_share is not None) else 0.0
            if change >= self.boost or (movement is not None and movement >= 2 * self.boost):
                target = self.max_fps
            elif self.fps > self.base:
                target = max(self.base, self.fps * 0.85)  # relax gradually
            if self.lat_ewma > self.budget_ms:
                target = min(target, self.fps * 0.8)
            self.fps = float(np.clip(min(target, hw_max, self.max_fps), self.min_fps, self.max_fps))
        if share is not None:
            self.prev_share = share
        self.history.append(self.fps)
        return 1.0 / self.fps

    def minute_stats(self) -> Dict[str, Optional[float]]:
        out = {"sample_fps_avg": round(float(np.mean(self.history)), 2) if self.history else None}
        self.history = []
        return out


class DynamicResolution:
    def __init__(self, cfg: Dict):
        r = cfg.get("resolution", {})
        self.enabled = r.get("adaptive", True)
        self.scales = sorted(r.get("scales", [0.5, 0.75, 1.0]))
        self.small_px = float(r.get("small_person_px", 40))
        self.allow_tiling = bool(r.get("tiling", True))
        self.budget_ms = float(cfg.get("sampling", {}).get("latency_budget_ms", 400))
        self.scale = 1.0 if 1.0 in self.scales else self.scales[-1]
        self.tiles = False
        self.history: List[Tuple[float, bool]] = []

    def update(self, shoulder_widths_px: Sequence[float], latency_ms: float) -> Tuple[float, bool]:
        """Decide scale and tiling for the NEXT frame from what the last frame showed."""
        if self.enabled and len(shoulder_widths_px) > 0:
            sw = np.asarray(shoulder_widths_px, float) / max(self.scale, 1e-6)  # in full-resolution pixels
            small_share = float(np.mean(sw < self.small_px))
            median_sw = float(np.median(sw))
            i = self.scales.index(self.scale) if self.scale in self.scales else len(self.scales) - 1
            if latency_ms > self.budget_ms and median_sw * self.scale > 2 * self.small_px and i > 0:
                i -= 1                       # people are big enough: shrink to save time
            elif latency_ms < 0.5 * self.budget_ms and small_share > 0.3 and i < len(self.scales) - 1:
                i += 1                       # many small people and spare time: go back up
            self.scale = self.scales[i]
            self.tiles = bool(self.allow_tiling and small_share > 0.3 and latency_ms < 0.6 * self.budget_ms
                              and self.scale == self.scales[-1])
            if latency_ms > self.budget_ms:
                self.tiles = False
        self.history.append((self.scale, self.tiles))
        return self.scale, self.tiles

    def minute_stats(self) -> Dict[str, Optional[float]]:
        if not self.history:
            return {"scale_avg": None, "tiling_pct": None}
        out = {"scale_avg": round(float(np.mean([s for s, _ in self.history])), 2),
               "tiling_pct": round(100 * float(np.mean([t for _, t in self.history])), 1)}
        self.history = []
        return out


def tile_grid(h: int, w: int, n: int = 2, overlap: float = 0.2) -> List[Tuple[int, int, int, int]]:
    """Overlapping tiles (x0, y0, x1, y1) covering the frame."""
    th, tw = int(h / (n - (n - 1) * overlap)), int(w / (n - (n - 1) * overlap))
    ys = np.linspace(0, h - th, n).astype(int)
    xs = np.linspace(0, w - tw, n).astype(int)
    return [(int(x), int(y), int(x + tw), int(y + th)) for y in ys for x in xs]


def nms(boxes: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Non-maximum suppression. boxes: (N, 5) x0,y0,x1,y1,score -> kept boxes (M, 5)."""
    if len(boxes) == 0:
        return boxes
    b = boxes[np.argsort(-boxes[:, 4])]
    keep = []
    while len(b):
        cur, b = b[0], b[1:]
        keep.append(cur)
        if not len(b):
            break
        ix = np.clip(np.minimum(cur[2], b[:, 2]) - np.maximum(cur[0], b[:, 0]), 0, None)
        iy = np.clip(np.minimum(cur[3], b[:, 3]) - np.maximum(cur[1], b[:, 1]), 0, None)
        inter = ix * iy
        area = lambda x: (x[..., 2] - x[..., 0]) * (x[..., 3] - x[..., 1])
        iou = inter / (area(cur) + area(b) - inter + 1e-9)
        # Also merge a box mostly contained in another (common at tile borders).
        contain = inter / (np.minimum(area(cur), area(b)) + 1e-9)
        b = b[(iou < iou_thr) & (contain < 0.8)]
    return np.asarray(keep)
