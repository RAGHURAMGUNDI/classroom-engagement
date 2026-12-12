"""F6: adaptive classroom baseline.

Three kinds of adaptation, all class-level:

1. Adaptive head-up threshold per zone. Camera height changes how high a nose
   sits above the shoulders when someone looks up, and back rows look
   different from front rows. During the first `calibration_minutes` the app
   collects a histogram of head heights per zone (counts only, no people) and
   picks the threshold that best separates "up" from "down" (Otsu's method),
   kept within `threshold_bounds`.
2. Within-session drift baseline. An exponentially weighted moving average and
   spread for each indicator; each minute is reported as a z-score against
   the class's own recent level, so "unusual for this class right now" is
   separated from "low in general".
3. Course/room baseline across sessions. If `baseline.context_key` is set
   (e.g. "EE101-LH101"), the session's per-minute averages update a running
   mean and SD for that key, so a lecture can be compared with the same
   course's usual pattern. Only those averages are stored.
"""

from __future__ import annotations

import math
import sqlite3
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

ZONES = ("front", "middle", "back")


def otsu_threshold(values: np.ndarray, bins: int = 64, bounds: Tuple[float, float] = (0.2, 0.8)) -> Optional[float]:
    """Threshold that maximises between-class variance of a 1-D sample."""
    values = np.asarray(values, float)
    values = values[~np.isnan(values)]
    if len(values) < 30:
        return None
    lo, hi = np.percentile(values, [1, 99])
    if hi - lo < 1e-6:
        return None
    hist, edges = np.histogram(values, bins=bins, range=(lo, hi))
    centres = (edges[:-1] + edges[1:]) / 2
    w = hist.astype(float) / hist.sum()
    omega, mu = np.cumsum(w), np.cumsum(w * centres)
    mu_t = mu[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / (omega * (1 - omega))
    sigma_b[~np.isfinite(sigma_b)] = 0
    # With well-separated groups the criterion is flat across the whole gap;
    # take the middle of that plateau rather than its first bin.
    near = np.where(sigma_b >= 0.995 * sigma_b.max())[0]
    thr = float((edges[near[0] + 1] + edges[near[-1] + 1]) / 2)
    return float(np.clip(thr, bounds[0], bounds[1]))


class AdaptiveThresholds:
    def __init__(self, cfg: Dict):
        b = cfg.get("baseline", {})
        self.enabled = b.get("adaptive_threshold", True)
        self.calib_s = 60 * b.get("calibration_minutes", 3)
        self.bounds = tuple(b.get("threshold_bounds", (0.2, 0.8)))
        self.default = cfg["features"]["head_up_ratio"]
        self.samples: Dict[str, List[float]] = {z: [] for z in ZONES}
        self.thresholds: Dict[str, float] = {z: self.default for z in ZONES}
        self.calibrated = False

    def observe(self, t: float, zone: str, pitch: Optional[float]):
        if not self.enabled or self.calibrated or pitch is None:
            return
        if t < self.calib_s:
            self.samples[zone].append(pitch)
        else:
            self.finalise()

    def finalise(self):
        if self.calibrated:
            return
        for z in ZONES:
            thr = otsu_threshold(np.asarray(self.samples[z]), bounds=self.bounds)
            if thr is not None:
                self.thresholds[z] = round(thr, 3)
        self.samples = {z: [] for z in ZONES}  # histogram data no longer needed
        self.calibrated = True

    def get(self, zone: str) -> float:
        return self.thresholds.get(zone, self.default) if self.enabled else self.default


class EWMABaseline:
    """Exponentially weighted mean and variance; returns a z-score for each new value.

    The first `warmup` values set the starting level and spread (no z-scores
    are given for them), then the baseline follows the class with weight alpha.
    """

    def __init__(self, alpha: float = 0.2, warmup: int = 8, sd_floor: float = 1e-3, alpha_var: Optional[float] = None):
        # The spread is updated more slowly than the level, so one noisy minute
        # does not make the next normal minute look extreme.
        self.alpha, self.warmup, self.sd_floor = alpha, warmup, sd_floor
        self.alpha_var = alpha / 4 if alpha_var is None else alpha_var
        self.mean: Optional[float] = None
        self.var = 0.0
        self.n = 0
        self._init: List[float] = []

    def update(self, x: Optional[float]) -> Optional[float]:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        if self.mean is None:
            self._init.append(float(x))
            if len(self._init) >= self.warmup:
                self.mean = float(np.mean(self._init))
                self.var = float(np.var(self._init, ddof=1)) if len(self._init) > 1 else 0.0
            self.n += 1
            return None
        z = (x - self.mean) / max(math.sqrt(self.var), self.sd_floor)
        d = x - self.mean
        self.mean += self.alpha * d
        self.var = (1 - self.alpha_var) * (self.var + self.alpha_var * d * d)
        self.n += 1
        return round(float(z), 2)


def welford_merge(n_a: int, mean_a: float, m2_a: float, values: List[float]) -> Tuple[int, float, float]:
    """Merge new values into a running (n, mean, M2) summary."""
    n, mean, m2 = n_a, mean_a, m2_a
    for x in values:
        n += 1
        d = x - mean
        mean += d / n
        m2 += d * (x - mean)
    return n, mean, m2


PROFILE_SCHEMA = """
CREATE TABLE IF NOT EXISTS baseline_contrib (
    session_id INTEGER REFERENCES sessions(id) ON DELETE CASCADE,
    context_key TEXT NOT NULL, indicator TEXT NOT NULL,
    n INTEGER, mean REAL, m2 REAL, created_at REAL
);
"""
# A course profile is the pooled summary of per-session contributions. Storing each
# session's (n, mean, M2) separately means deleting a session (or retention purging
# it) also removes its contribution: the profile is recomputed on read.


def _pool(parts):
    """Chan et al. parallel combination of (n, mean, M2) summaries."""
    n, mean, m2 = 0, 0.0, 0.0
    for nb, mb, m2b in parts:
        if not nb:
            continue
        d = mb - mean
        tot = n + nb
        mean += d * nb / tot
        m2 += m2b + d * d * n * nb / tot
        n = tot
    return n, mean, m2


def update_profile(con: sqlite3.Connection, key: str, per_indicator: Dict[str, List[float]],
                   session_id: int = None) -> None:
    con.executescript(PROFILE_SCHEMA)
    for ind, vals in per_indicator.items():
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        n, mean, m2 = welford_merge(0, 0.0, 0.0, vals)
        con.execute("INSERT INTO baseline_contrib VALUES (?,?,?,?,?,?,?)",
                    (session_id, key, ind, n, mean, m2, time.time()))
    con.commit()


def read_profile(con: sqlite3.Connection, key: str) -> Dict[str, Tuple[float, float, int]]:
    con.executescript(PROFILE_SCHEMA)
    rows = con.execute("SELECT indicator, n, mean, m2 FROM baseline_contrib WHERE context_key=?", (key,)).fetchall()
    by: Dict[str, list] = {}
    for ind, n, mean, m2 in rows:
        by.setdefault(ind, []).append((n, mean, m2))
    out = {}
    for ind, parts in by.items():
        n, mean, m2 = _pool(parts)
        out[ind] = (mean, math.sqrt(m2 / (n - 1)) if n > 1 else 0.0, n)
    return out
