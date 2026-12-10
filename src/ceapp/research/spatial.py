"""F7: spatial participation inequality.

Is participation spread evenly across the room, or concentrated in some
areas (e.g. front rows)? The room is split into a grid (rows x cols, image or
room coordinates). Over windows of `window_minutes`, each cell gets:
people visible, head-up share, hand raises per person-minute, movement.

Cells with fewer than `min_group_size` people on average are left out
entirely (privacy, and too few people for a fair number).

Per window, across eligible cells:
- Gini coefficient of hand-raise rate and of head-up share (0 = perfectly
  even, towards 1 = concentrated in few cells)
- front-to-back gradient: change in head-up share per row moving back
  (negative = less head-up further back)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def gini(values) -> Optional[float]:
    x = np.sort(np.asarray([v for v in values if v is not None], float))
    if len(x) < 2 or np.any(x < 0):
        return None
    if x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1) / n)


def gradient(rows: List[int], values: List[float]) -> Optional[float]:
    """Least-squares slope of value against row index (0 = front)."""
    if len(set(rows)) < 2:
        return None
    return float(np.polyfit(np.asarray(rows, float), np.asarray(values, float), 1)[0])


class SpatialCollector:
    def __init__(self, cfg: Dict):
        s = cfg.get("spatial", {})
        self.rows, self.cols = s.get("rows", 3), s.get("cols", 2)
        self.window_s = 60 * s.get("window_minutes", 5)
        self.min_group = cfg["privacy"]["min_group_size"]
        self.room_depth = cfg.get("room", {}).get("depth_m")
        self.room_width = cfg.get("room", {}).get("width_m")
        self.window_start = 0.0
        self._reset()

    def _reset(self):
        self.frames = 0
        self.cells = defaultdict(lambda: {"pf": 0, "up": 0.0, "up_n": 0, "hands": 0, "move": 0.0, "move_n": 0})

    def cell_of(self, s: Dict) -> Tuple[int, int]:
        """Row 0 = front. Uses room depth if calibrated, otherwise image height (front = bottom)."""
        if s.get("room") is not None and self.room_depth and self.room_width:
            fy = float(np.clip(s["room"][1] / self.room_depth, 0, 0.999))
            fx = float(np.clip(s["room"][0] / self.room_width, 0, 0.999))
            return int(fy * self.rows), int(fx * self.cols)
        fy = float(np.clip(1 - s["y_norm"], 0, 0.999))
        fx = float(np.clip(s["x_norm"], 0, 0.999))
        return int(fy * self.rows), int(fx * self.cols)

    def add_frame(self, t: float, states: List[Dict]) -> Optional[Dict]:
        """Returns a finished window summary when a window closes."""
        done = None
        if t - self.window_start >= self.window_s and self.frames:
            done = self.flush()
            self.window_start = t
        self.frames += 1
        for s in states:
            if s.get("excluded"):
                continue
            c = self.cells[self.cell_of(s)]
            c["pf"] += 1
            if s.get("p_head_up") is not None:
                c["up"] += s["p_head_up"]
                c["up_n"] += 1
            c["hands"] += int(s.get("hand_onset", 0))
            if s.get("movement") is not None:
                c["move"] += s["movement"]
                c["move_n"] += 1
        return done

    def flush(self) -> Optional[Dict]:
        if not self.frames:
            return None
        minutes = max(self.window_s / 60.0, 1e-6)
        span_min = None
        cells_out = []
        for (r, c), v in sorted(self.cells.items()):
            people = v["pf"] / self.frames
            if people < self.min_group:
                continue
            cells_out.append({
                "row": r, "col": c, "people_mean": round(people, 2),
                "head_up_pct": round(100 * v["up"] / v["up_n"], 1) if v["up_n"] else None,
                "hand_rate": round(v["hands"] / (people * minutes), 4),  # raises per person-minute
                "movement": round(v["move"] / v["move_n"], 4) if v["move_n"] else None,
            })
        ups = [(c["row"], c["head_up_pct"]) for c in cells_out if c["head_up_pct"] is not None]
        summary = {
            "window_start_s": round(self.window_start, 1),
            "n_cells": len(cells_out),
            "gini_head_up": None if len(ups) < 2 else round(gini([u for _, u in ups]), 3),
            "gini_hands": None if len(cells_out) < 2 else round(gini([c["hand_rate"] for c in cells_out]), 3),
            "front_back_gradient": None if len(ups) < 2 else round(gradient([r for r, _ in ups], [u for _, u in ups]), 2),
            "cells": cells_out,
        }
        self._reset()
        return summary
