"""F3: collective behaviour synchronisation.

Three class-level measures per minute:

1. Group synchrony index (variance-ratio method):
       Q = var(mean series across students) / (mean of each student's SD)^2
   Q ~ 1 when everyone changes together, ~1/N when independent. Computed for
   head height (head-up probability) and for movement, using only students
   tracked through most of the minute.
2. Collective transitions: moments when the class share of "head up" changes
   by more than `transition_delta` within `transition_window_s` seconds
   (e.g. most of the room looks up at a new slide).
3. Front-to-back lag: delay (seconds) at which the back zone's head-up series
   best matches the front zone's. Positive = the back reacts later.

Track numbers are used only inside the minute and then discarded.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Tuple

import numpy as np


def variance_ratio(matrix: np.ndarray) -> Optional[float]:
    """matrix: students x time. Returns Q in [0, 1] (None if not computable)."""
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < 3:
        return None
    sd = matrix.std(axis=1)
    denom = float(np.mean(sd)) ** 2
    if denom < 1e-9:
        return None
    return float(min(1.0, matrix.mean(axis=0).var() / denom))


def collective_transitions(times: List[float], shares: List[float], window_s: float, delta: float,
                           refractory_s: float = 10.0) -> List[Tuple[float, float]]:
    """Return (time, change) where the class share jumps by >= delta within window_s."""
    events, last = [], -1e9
    t, s = np.asarray(times), np.asarray(shares)
    j = 0
    for i in range(len(t)):
        while t[i] - t[j] > window_s:
            j += 1
        change = s[i] - s[j]
        if abs(change) >= delta and t[i] - last >= refractory_s:
            events.append((float(t[i]), float(change)))
            last = t[i]
    return events


def best_lag(a: np.ndarray, b: np.ndarray, dt: float, max_lag_s: float) -> Optional[float]:
    """Lag (s) at which b best matches a. Positive: b follows a."""
    if len(a) < 6 or len(a) != len(b) or a.std() < 1e-6 or b.std() < 1e-6:
        return None
    a, b = (a - a.mean()) / a.std(), (b - b.mean()) / b.std()
    # Never try a lag as long as the series (with few samples per minute, e.g. a slow CPU
    # analysing many cameras, a[:len(a) - k] wrapped around and crashed the session;
    # found in the round-5 real-CCTV benchmark).
    max_k = max(1, min(int(max_lag_s / dt), len(a) - 4))
    best, best_k = -2.0, 0
    for k in range(-max_k, max_k + 1):
        x, y = (a[:len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:len(b) + k])
        if len(x) < 4:
            continue
        r = float(np.mean(x * y))
        if r > best:
            best, best_k = r, k
    return round(best_k * dt, 2)


class SynchronyCollector:
    def __init__(self, cfg: Dict):
        s = cfg.get("synchrony", {})
        self.min_presence = s.get("min_presence", 0.8)
        self.window_s = s.get("transition_window_s", 6)
        self.delta = s.get("transition_delta", 0.3)
        self.max_lag_s = s.get("max_lag_s", 10)
        self.min_group = cfg["privacy"]["min_group_size"]
        self.reset()

    def reset(self):
        self.times: List[float] = []
        self.head: Dict[int, Dict[int, float]] = defaultdict(dict)   # tid -> frame -> value
        self.move: Dict[int, Dict[int, float]] = defaultdict(dict)
        self.share, self.front, self.back = [], [], []

    def add_frame(self, t: float, states: List[Dict]):
        k = len(self.times)
        self.times.append(t)
        ups = []
        zone_vals = {"front": [], "back": []}
        for s in states:
            if s.get("p_head_up") is not None:
                self.head[s["tid"]][k] = s["p_head_up"]
                ups.append(s["p_head_up"])
                if s.get("zone") in zone_vals:
                    zone_vals[s["zone"]].append(s["p_head_up"])
            if s.get("movement") is not None:
                self.move[s["tid"]][k] = s["movement"]
        self.share.append(float(np.mean(ups)) if ups else np.nan)
        self.front.append(float(np.mean(zone_vals["front"])) if zone_vals["front"] else np.nan)
        self.back.append(float(np.mean(zone_vals["back"])) if zone_vals["back"] else np.nan)

    def _matrix(self, series: Dict[int, Dict[int, float]]) -> np.ndarray:
        n = len(self.times)
        rows = []
        for vals in series.values():
            if len(vals) < self.min_presence * n:
                continue
            row, last = [], None
            for k in range(n):  # fill short gaps with the last value
                last = vals.get(k, last)
                row.append(np.nan if last is None else last)
            row = np.asarray(row, float)
            if np.isnan(row).any():
                row[np.isnan(row)] = np.nanmean(row)
            rows.append(row)
        return np.asarray(rows) if rows else np.zeros((0, 0))

    def flush(self) -> Dict[str, Optional[float]]:
        out = {"sync_head_q": None, "sync_motion_q": None, "collective_transitions": None, "sync_lag_back_s": None}
        if len(self.times) >= 3:
            mh, mm = self._matrix(self.head), self._matrix(self.move)
            if mh.shape[0] >= self.min_group:
                q = variance_ratio(mh)
                out["sync_head_q"] = None if q is None else round(q, 3)
            if mm.shape[0] >= self.min_group:
                q = variance_ratio(mm)
                out["sync_motion_q"] = None if q is None else round(q, 3)
            sh = np.asarray(self.share)
            ok = ~np.isnan(sh)
            if ok.sum() >= 3:
                out["collective_transitions"] = len(collective_transitions(
                    list(np.asarray(self.times)[ok]), list(sh[ok]), self.window_s, self.delta))
            f, b = np.asarray(self.front), np.asarray(self.back)
            both = ~np.isnan(f) & ~np.isnan(b)
            if both.sum() >= 6:
                dt = float(np.median(np.diff(self.times))) if len(self.times) > 1 else 1.0
                out["sync_lag_back_s"] = best_lag(f[both], b[both], dt, self.max_lag_s)
        self.reset()
        return out
