"""Audio-video time alignment and clock-drift correction.

Audio and video come from different devices with different clocks, so the mapping
from audio time to video time is modelled as linear:

    t_video = a + b * t_audio        (offset a seconds, drift (b - 1); e.g. b = 1.0001
                                      means the audio clock loses 0.1 ms per second)

Two ways to estimate (a, b):

1. sync events (preferred): the same deliberate event in both streams (a clap or a
   clapper at the start AND end of the session). With >= 2 matched events, least
   squares; with 1, offset only (b = 1).
2. automatic: windowed cross-correlation of a signal both streams share (e.g. class
   speech fraction from audio vs class movement from video, both driven by group
   activity), one lag per window, then a robust (Theil-Sen) line through the
   (window centre, lag) points. Windows whose correlation peak is weak are dropped.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


class AVClock:
    def __init__(self, offset_s: float = 0.0, rate: float = 1.0):
        self.a, self.b = float(offset_s), float(rate)

    def to_video(self, t_audio: float) -> float:
        return self.a + self.b * t_audio

    @property
    def drift_ppm(self) -> float:
        return (self.b - 1.0) * 1e6


def from_events(t_audio: Sequence[float], t_video: Sequence[float]) -> AVClock:
    ta, tv = np.asarray(t_audio, float), np.asarray(t_video, float)
    if len(ta) == 0:
        return AVClock()
    if len(ta) == 1:
        return AVClock(tv[0] - ta[0], 1.0)
    b, a = np.polyfit(ta, tv, 1)
    return AVClock(a, b)


def clap_onsets(levels_db: Sequence[float], dt: float, jump_db: float = 20.0, refractory_s: float = 2.0,
                min_level_db: float = -20.0) -> List[float]:
    """Times of sudden, loud level jumps (>= jump_db within one frame, reaching at least
    min_level_db) - candidate sync claps. Speech onsets are rarely that sudden AND that loud."""
    l = np.asarray(levels_db, float)
    out, last = [], -1e9
    for i in range(1, len(l)):
        if l[i] - l[i - 1] >= jump_db and l[i] >= min_level_db and i * dt - last >= refractory_s:
            out.append(i * dt)
            last = i * dt
    return out


def _xcorr_lag(a: np.ndarray, b: np.ndarray, max_k: int) -> Tuple[Optional[int], float, float]:
    """Best lag k (b[t+k] ~ a[t]) on first differences; returns (k, peak r, second-best ratio)."""
    da, db = np.diff(a), np.diff(b)
    scores = {}
    for k in range(-max_k, max_k + 1):
        x, y = (da[: len(da) - k], db[k:]) if k >= 0 else (da[-k:], db[: len(db) + k])
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.sum() < 20 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            continue
        scores[k] = float(np.corrcoef(x[ok], y[ok])[0, 1])
    if not scores:
        return None, 0.0, 1.0
    best = max(scores, key=scores.get)
    rest = [v for k, v in scores.items() if abs(k - best) > 2]
    ratio = max(rest) / scores[best] if rest and scores[best] > 0 else 1.0
    return best, scores[best], ratio


def theil_sen(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    slopes = [(y[j] - y[i]) / (x[j] - x[i]) for i, j in combinations(range(len(x)), 2) if x[j] != x[i]]
    b = float(np.median(slopes)) if slopes else 0.0
    a = float(np.median(y - b * x))
    return a, b


def estimate_offset_drift(sig_audio: Sequence[float], sig_video: Sequence[float], dt: float,
                          window_s: float = 300.0, step_s: float = 150.0, max_lag_s: float = 5.0,
                          min_r: float = 0.15, max_ratio: float = 0.8) -> Dict:
    """Automatic (a, b) from two signals sampled on the SAME nominal grid (dt seconds).

    Returns {"clock": AVClock, "windows": [(centre_s, lag_s, r)], "reliable": bool}.
    lag_s > 0 means the video shows things later than the audio at that point.
    """
    a = np.asarray(sig_audio, float)
    v = np.asarray(sig_video, float)
    n = min(len(a), len(v))
    w, st, mk = int(window_s / dt), int(step_s / dt), int(max_lag_s / dt)
    pts = []
    for s0 in range(0, max(1, n - w + 1), max(1, st)):
        k, r, ratio = _xcorr_lag(a[s0:s0 + w], v[s0:s0 + w], mk)
        if k is not None and r >= min_r and ratio < max_ratio:
            pts.append(((s0 + w / 2) * dt, k * dt, r))
    if not pts:
        return {"clock": AVClock(), "windows": [], "reliable": False}
    if len(pts) == 1:
        return {"clock": AVClock(pts[0][1], 1.0), "windows": pts, "reliable": True}
    centres = np.array([p[0] for p in pts])
    lags = np.array([p[1] for p in pts])
    a0, slope = theil_sen(centres, lags)       # lag(t) = a0 + slope * t (video vs audio)
    return {"clock": AVClock(a0, 1.0 + slope), "windows": pts, "reliable": len(pts) >= 3}
