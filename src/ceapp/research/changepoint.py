"""F10: statistical behaviour change-point detection.

Finds moments where the class's behaviour shifts to a new level and stays
there (e.g. head-up share drops after minute 25), as opposed to normal
minute-to-minute noise.

- Offline (end of session): PELT (Killick et al. 2012) with a Gaussian
  mean-shift cost on 10-second bins of each class-level indicator. The noise
  level is estimated robustly from the data (median absolute difference), and
  the penalty is BIC-like: beta * sigma^2 * log(n). A minimum segment length
  avoids reacting to brief blips.
- Online (live): a two-sided CUSUM per indicator raises an alert flag in the
  minute when a sustained shift starts, standardised against the session's
  own early level.

Change points describe WHEN class behaviour changed, not why.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional

import numpy as np


def robust_sigma(x: np.ndarray) -> float:
    """Noise SD from first differences (insensitive to the level shifts we look for)."""
    d = np.diff(x)
    if len(d) < 2:
        return float(np.std(x)) or 1e-6
    return float(max(np.median(np.abs(d - np.median(d))) * 1.4826 / math.sqrt(2), 1e-6))


def noise_model(x: np.ndarray, window: int = 13):
    """(marginal noise SD, lag-1 autocorrelation) of x around a running median.

    The running median follows level shifts, so the residuals are mostly noise.
    Minute-to-minute class signals are autocorrelated; ignoring that makes a
    Gaussian change-point penalty far too small (review issue 6).
    """
    x = np.asarray(x, float)
    n = len(x)
    if n < 5:
        return robust_sigma(x), 0.0
    h = max(1, min(window, n) // 2)
    med = np.array([np.median(x[max(0, i - h): i + h + 1]) for i in range(n)])
    r = x - med
    sd = float(max(np.median(np.abs(r - np.median(r))) * 1.4826, robust_sigma(x), 1e-6))
    rc = r - r.mean()
    den = float(np.sum(rc * rc))
    rho = float(np.sum(rc[1:] * rc[:-1]) / den) if den > 0 else 0.0
    return sd, float(min(max(rho, 0.0), 0.95))


def pelt(x: np.ndarray, penalty: float, min_size: int = 3) -> List[int]:
    """Indices where a new segment starts (excluding 0). Gaussian mean-change cost."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * min_size:
        return []
    cs, cs2 = np.concatenate([[0], np.cumsum(x)]), np.concatenate([[0], np.cumsum(x * x)])

    def cost(s: int, e: int) -> float:  # segment x[s:e]
        m = e - s
        sm = cs[e] - cs[s]
        return (cs2[e] - cs2[s]) - sm * sm / m

    f = np.full(n + 1, np.inf)
    f[0] = -penalty
    last = np.zeros(n + 1, int)
    cands = [0]
    for t in range(min_size, n + 1):
        vals = [(f[s] + cost(s, t) + penalty, s) for s in cands if t - s >= min_size]
        if not vals:
            continue
        best, s_best = min(vals)
        f[t], last[t] = best, s_best
        # Pruning: drop candidates that can never be optimal again.
        cands = [s for s in cands if t - s < min_size or f[s] + cost(s, t) <= f[t]] + [t]
    cps, t = [], n
    while t > 0:
        s = last[t]
        if s > 0:
            cps.append(s)
        t = s
    return sorted(set(cps))


def contiguous_runs(t: np.ndarray, ok: np.ndarray, max_gap_factor: float = 1.5) -> List[np.ndarray]:
    """Index arrays of contiguous observed stretches. A run ends at a missing value (e.g. a
    minute hidden for privacy) or where the time step jumps (> max_gap_factor x the usual step).
    Change points are searched inside runs only: hidden stretches are never bridged (R1-02)."""
    idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return []
    steps = np.diff(t[idx])
    usual = float(np.median(np.diff(t))) if len(t) > 1 else 1.0
    runs, start = [], 0
    for i in range(1, len(idx)):
        if idx[i] != idx[i - 1] + 1 or steps[i - 1] > max_gap_factor * usual:
            runs.append(idx[start:i])
            start = i
    runs.append(idx[start:])
    return runs


def detect_changes(times: List[float], values: List[Optional[float]], beta: float = 3.0,
                   min_size: int = 6, min_strength: float = 2.5, min_delta: float = 0.0) -> List[Dict]:
    """Return change points with before/after means and strength.

    - Searched separately inside each contiguous observed run (gaps are not bridged).
    - Noise: SD and lag-1 autocorrelation around a running median, pooled over runs; the PELT
      penalty and the strength use the LONG-RUN SD sigma * sqrt((1 + rho) / (1 - rho)), so
      slow wandering of autocorrelated series is not mistaken for a change.
    - Changes weaker than min_strength (long-run SDs) or smaller than min_delta are dropped,
      then neighbouring segments are re-measured.
    """
    t = np.asarray(times, float)
    v = np.asarray([np.nan if x is None else x for x in values], float)
    runs = [r for r in contiguous_runs(t, ~np.isnan(v)) if len(r) >= 2 * min_size]
    if not runs:
        return []
    noise = [noise_model(v[r], 2 * min_size + 1) for r in runs]
    w = np.array([len(r) for r in runs], float)
    sigma = float(np.sqrt(np.sum(w * np.array([n[0] for n in noise]) ** 2) / w.sum()))
    rho = float(np.sum(w * np.array([n[1] for n in noise])) / w.sum())
    lr_sd = sigma * math.sqrt((1 + rho) / (1 - rho))
    out = []
    for r in runs:
        vr, tr = v[r], t[r]
        cps = pelt(vr, beta * lr_sd * lr_sd * math.log(len(vr)), min_size)
        while True:
            bounds = [0] + cps + [len(vr)]
            stats = []
            for i, cp in enumerate(cps):
                before, after = vr[bounds[i]:cp], vr[cp:bounds[i + 2]]
                delta = float(after.mean() - before.mean())
                stats.append((abs(delta) / lr_sd, abs(delta), cp, before.mean(), after.mean(), delta))
            weak = [x for x in stats if x[0] < min_strength or x[1] < min_delta]
            if not weak:
                break
            cps.remove(min(weak)[2])
        out += [{"t_s": float(tr[cp]), "mean_before": float(bm), "mean_after": float(am), "delta": d,
                 "strength": st} for st, _, cp, bm, am, d in stats]
    return out


class Cusum:
    """Two-sided CUSUM on standardised values. k: slack, h: alarm threshold (in SDs)."""

    def __init__(self, k: float = 0.5, h: float = 5.0, warmup: int = 5):
        self.k, self.h, self.warmup = k, h, warmup
        self.ref: List[float] = []
        self.mu = self.sd = None
        self.pos = self.neg = 0.0

    def update(self, x: Optional[float]) -> int:
        """Returns +1 (upward shift alarm), -1 (downward), or 0."""
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return 0
        if self.mu is None:
            self.ref.append(x)
            if len(self.ref) >= self.warmup:
                self.mu = float(np.mean(self.ref))
                self.sd = max(float(np.std(self.ref)), 1e-3)
            return 0
        z = (x - self.mu) / self.sd
        self.pos = max(0.0, self.pos + z - self.k)
        self.neg = max(0.0, self.neg - z - self.k)
        if self.pos > self.h:
            self.pos = self.neg = 0.0
            self.mu = x  # restart around the new level
            return 1
        if self.neg > self.h:
            self.pos = self.neg = 0.0
            self.mu = x
            return -1
        return 0


class BinSeries:
    """Class-level shares in fixed time bins for the whole session (aggregate only)."""

    def __init__(self, bin_s: float, keys):
        self.bin_s, self.keys = bin_s, list(keys)
        self.sums: Dict[int, Dict[str, List[float]]] = {}

    def add(self, t: float, values: Dict[str, Optional[float]]):
        b = self.sums.setdefault(int(t // self.bin_s), {k: [] for k in self.keys})
        for k in self.keys:
            if values.get(k) is not None:
                b[k].append(values[k])

    def series(self, key: str):
        bins = sorted(self.sums)
        return ([(b + 0.5) * self.bin_s for b in bins],
                [float(np.mean(self.sums[b][key])) if self.sums[b][key] else None for b in bins])
