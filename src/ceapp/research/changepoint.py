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


def detect_changes(times: List[float], values: List[Optional[float]], beta: float = 3.0,
                   min_size: int = 6, min_strength: float = 3.0, min_delta: float = 0.0) -> List[Dict]:
    """Return change points with before/after means and strength (shift / noise SD).

    Changes weaker than min_strength (in noise SDs) or smaller than min_delta
    (in the indicator's own units) are dropped, so only sustained, sizeable
    shifts are reported. Neighbouring segments are re-measured after dropping.
    """
    t = np.asarray(times, float)
    v = np.asarray([np.nan if x is None else x for x in values], float)
    ok = ~np.isnan(v)
    t, v = t[ok], v[ok]
    if len(v) < 2 * min_size:
        return []
    sigma, rho = noise_model(v, 2 * min_size + 1)
    # long-run variance factor (1 + rho) / (1 - rho) for AR(1)-like noise
    lr = (1 + rho) / (1 - rho)
    cps = pelt(v, beta * lr * sigma * sigma * math.log(len(v)), min_size)
    while True:  # drop the weakest change below the bar, then re-measure, until all pass
        bounds = [0] + cps + [len(v)]
        stats = []
        for i, cp in enumerate(cps):
            before, after = v[bounds[i]:cp], v[cp:bounds[i + 2]]
            delta = float(after.mean() - before.mean())
            stats.append((abs(delta) / sigma, abs(delta), cp, before.mean(), after.mean(), delta))
        weak = [s for s in stats if s[0] < min_strength or s[1] < min_delta]
        if not weak:
            break
        cps.remove(min(weak)[2])
    return [{"t_s": float(t[cp]), "mean_before": float(b), "mean_after": float(a), "delta": d, "strength": st}
            for st, _, cp, b, a, d in stats]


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
