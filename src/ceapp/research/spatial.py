"""F7: spatial participation inequality.

Is participation spread evenly across the room, or concentrated in some
areas (e.g. front rows)? The room is split into cells: each ROW of cells is
one of the zones (front, middle, back), split into `spatial.cols` columns,
so cells are always sub-divisions of zones (disclosure rule R3: two published
groupings can never be differenced into a thin strip of seats).

Over windows of `window_minutes`, each cell gets: people visible, share of
students with head raised, hand-raise events per person-minute, movement.

Disclosure control (src/ceapp/disclosure.py):
- R1/R4: a cell is stored only if it had at least `min_group_size` people in
  EVERY minute of the window (so a suppressed minute cannot be recovered as
  window total minus published minutes);
- R2: within each zone and across the room, the suppressed cells together
  hold 0 or at least `min_group_size` people; otherwise more cells are
  suppressed.

Per window, across stored cells:
- Gini coefficient of hand-raise rate and of head-raised share (0 = perfectly
  even, towards 1 = concentrated in few cells)
- front-to-back gradient: change in head-raised share per zone moving back
  (negative = less further back)
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..disclosure import complementary

ZONE_ROW = {"front": 0, "middle": 1, "back": 2}


def _r(x, nd):
    return None if x is None else round(x, nd)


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
        self.cols = s.get("cols", 2)
        self.window_s = 60 * s.get("window_minutes", 5)
        self.min_group = cfg["privacy"]["min_group_size"]
        self.room_width = cfg.get("room", {}).get("width_m")
        self.cfg = cfg
        self.window_start = 0.0
        self._reset()

    def _reset(self):
        self.frames = 0
        self.cells = defaultdict(lambda: {"pf": 0, "up": 0.0, "up_n": 0, "hands": 0, "move": 0.0, "move_n": 0})
        # per-minute people counts per cell, for rule R4
        self.minute_frames: Dict[int, int] = defaultdict(int)
        self.minute_people: Dict[Tuple[int, int], Dict[int, int]] = defaultdict(lambda: defaultdict(int))

    def cell_of(self, s: Dict) -> Tuple[int, int]:
        """(row, col): row = zone (0 front, 1 middle, 2 back); col across the room."""
        zone = s.get("zone")
        if zone is None:
            from ..aggregate import zone_of
            zone = zone_of(s["y_norm"], self.cfg, s.get("room"))
        row = ZONE_ROW[zone]
        if s.get("room") is not None and self.room_width:
            fx = float(np.clip(s["room"][0] / self.room_width, 0, 0.999))
        else:
            fx = float(np.clip(s["x_norm"], 0, 0.999))
        return row, int(fx * self.cols)

    def note_minute(self, m: int) -> None:
        """Called when a minute is saved (kept for symmetry with the minute rows)."""
        return None

    def add_frame(self, t: float, states: List[Dict]) -> Optional[Dict]:
        """Returns a finished window summary when a window closes."""
        done = None
        if t - self.window_start >= self.window_s and self.frames:
            done = self.flush()
            self.window_start = t
        self.frames += 1
        minute = int(t // 60)
        self.minute_frames[minute] += 1
        per_cell: Dict[tuple, List[Dict]] = defaultdict(list)
        for s in states:
            if not s.get("excluded"):
                per_cell[self.cell_of(s)].append(s)
        for key, members in per_cell.items():
            c = self.cells[key]
            c["pf"] += len(members)
            self.minute_people[key][minute] += len(members)
            c["hands"] += sum(int(s.get("hand_onset", 0)) for s in members)
            # R1-01: a cell's behaviour values use only frames where >= k students in that cell
            # had a valid measurement of that indicator
            ups = [s["p_head_up"] for s in members if s.get("p_head_up") is not None]
            if len(ups) >= self.min_group:
                c["up"] += float(np.sum(ups))
                c["up_n"] += len(ups)
            mv = [s["movement"] for s in members if s.get("movement") is not None]
            if len(mv) >= self.min_group:
                c["move"] += float(np.sum(mv))
                c["move_n"] += len(mv)
        return done

    def _min_minute_people(self, key) -> float:
        """Smallest per-minute average number of people in this cell over the window."""
        vals = [self.minute_people[key].get(m, 0) / f for m, f in self.minute_frames.items() if f]
        return float(min(vals)) if vals else 0.0

    def flush(self) -> Optional[Dict]:
        if not self.frames:
            return None
        minutes = max(self.window_s / 60.0, 1e-6)
        keys = [(r, c) for r in range(3) for c in range(self.cols)]
        size = {k: self._min_minute_people(k) for k in keys}  # conservative group size (R4)
        primary = {k for k in keys if size[k] < self.min_group}
        # R2 inside each zone, then across the room
        supp = set()
        for r in range(3):
            zone_keys = [k for k in keys if k[0] == r]
            supp |= set(complementary({k: size[k] for k in zone_keys}, [k for k in zone_keys if k in primary], self.min_group))
        supp = set(complementary(size, supp, self.min_group))

        cells_out = []
        for key in keys:
            if key in supp or key not in self.cells:
                continue
            v = self.cells[key]
            people = v["pf"] / self.frames
            cells_out.append({
                "row": key[0], "col": key[1], "people_mean": round(people, 2),
                "head_up_pct": round(100 * v["up"] / v["up_n"], 1) if v["up_n"] else None,
                "hand_rate": round(v["hands"] / (people * minutes), 4),  # raises per person-minute
                "movement": round(v["move"] / v["move_n"], 4) if v["move_n"] else None,
            })
        ups = [(c["row"], c["head_up_pct"]) for c in cells_out if c["head_up_pct"] is not None]
        summary = {
            "window_start_s": round(self.window_start, 1),
            "n_cells": len(cells_out),
            "gini_head_up": _r(gini([u for _, u in ups]), 3),
            "gini_hands": _r(gini([c["hand_rate"] for c in cells_out]), 3),
            "front_back_gradient": _r(gradient([r for r, _ in ups], [u for _, u in ups]), 2),
            "cells": cells_out,
        }
        self._reset()
        return summary
