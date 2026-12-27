"""F8: accessibility-aware and uncertainty-aware predictions.

Uncertainty
- Each yes/no posture call becomes a probability. It is close to 0 or 1 when
  the measurement is far from the threshold AND the body points are confident,
  and close to 0.5 when the measurement is borderline or the points are unsure.
- Class shares come with a Wilson confidence interval. The effective sample
  size is the average number of people per frame (frames from the same minute
  are not independent, so this is deliberately conservative).
- When the interval is too wide or too few people are visible, the minute is
  flagged "uncertain" instead of showing a falsely precise number.

Accessibility
- Missing limbs or hidden body parts make a feature UNKNOWN, never "no".
- Personal reference: a student who habitually holds their head lower (seat
  geometry, posture, disability) is compared with their own typical head
  height during the session, not only the population threshold.
- Excluded regions: e.g. an accessible-seating area can be set so only
  presence is counted there, with no posture judgements.
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..features import L_EAR, NOSE, R_EAR, PersonFeatures


def _sigmoid(x: float) -> float:
    """Numerically safe logistic function. Real footage produced inputs far beyond +-709
    (e.g. a tiny, distant person whose shoulder width is near zero), where math.exp
    overflowed and stopped the whole session (found in the round-5 RTSP benchmark)."""
    if x != x:                       # NaN: no evidence either way
        return 0.5
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 700.0)))
    z = math.exp(max(x, -700.0))
    return z / (1.0 + z)


def soft_probability(value: Optional[float], threshold: float, scale: float, confidence: float,
                     greater_is_yes: bool = True) -> Optional[float]:
    """Probability that `value` is on the "yes" side of `threshold`.

    scale: how far from the threshold counts as clearly decided.
    confidence: 0..1 reliability of the underlying body points; at 0 the answer is 0.5.
    """
    if value is None:
        return None
    margin = (value - threshold) / max(scale, 1e-6)
    if not greater_is_yes:
        margin = -margin
    w = float(np.clip(confidence, 0.0, 1.0))
    return w * _sigmoid(4.0 * margin) + (1 - w) * 0.5


def point_confidence(p: PersonFeatures, idx: Sequence[int]) -> float:
    if p.scores is None:
        return 1.0
    return float(np.clip(np.mean(p.scores[list(idx)]), 0, 1))


def person_probabilities(p: PersonFeatures, cfg: Dict, head_thr: Optional[float] = None) -> Dict[str, Optional[float]]:
    f = cfg["features"]
    thr = f["head_up_ratio"] if head_thr is None else head_thr
    c_head = point_confidence(p, [NOSE, 5, 6])
    c_face = point_confidence(p, [NOSE, L_EAR, R_EAR])
    p_up = soft_probability(p.pitch, thr, 0.15, c_head)
    p_face = None
    if p.yaw is not None:
        p_face = soft_probability(abs(p.yaw), f["facing_yaw_max"], 0.1, c_face, greater_is_yes=False)
    return {"head_up": p_up, "looking_down": None if p_up is None else 1 - p_up, "facing_front": p_face}


def wilson_interval(share: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    """Wilson score interval for a proportion (share in 0..1)."""
    if n <= 0:
        return 0.0, 1.0
    denom = 1 + z * z / n
    centre = (share + z * z / (2 * n)) / denom
    half = z * math.sqrt(share * (1 - share) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def z_for(level: float) -> float:
    return {0.90: 1.645, 0.95: 1.96, 0.99: 2.576}.get(round(level, 2), 1.96)


class ShareWithUncertainty:
    """Accumulates probability-weighted shares for one indicator over a minute.

    Interval method (review issue 6). The same students are seen in every frame,
    so frames are NOT independent. The minute share is the ratio estimator
    r = sum(y_i) / sum(m_i) over tracks i (y_i = summed probabilities, m_i =
    frames in which track i was measured), with the cluster-robust
    (linearisation) variance, tracks as clusters, which allows any correlation
    between one person's frames.

    Track fragmentation: if one person's track breaks into several ids, the
    clusters look more numerous and more independent than they are, and the
    interval gets too narrow. With G = the largest number of people measured
    in one frame (an upper bound on real people if nobody leaves and returns
    under a new id), the variance is multiplied by n_ids / G (exact when the
    fragments of one person are perfectly correlated, conservative otherwise)
    and the t quantile uses G - 1 degrees of freedom.

    What it covers: sampling variation between students and over time within
    the minute. What it does NOT cover: pose-model and rule misclassification,
    which is usually the larger error and needs annotated video
    (docs/validation_protocol.md).

    Falls back to the earlier Wilson interval (n = mean people per frame) when
    track ids are missing; ci_method records which was used. Track ids exist
    only in memory for the current minute.
    """

    def __init__(self):
        self.frame_shares: List[float] = []
        self.frame_n: List[int] = []
        self.unknown = 0
        self.total = 0
        self.y: Dict = {}
        self.m: Dict = {}
        self.has_ids = True
        self.max_people = 0

    def add_frame(self, probs: Iterable[Optional[float]], ids: Optional[Iterable] = None):
        probs = list(probs)
        ids = list(ids) if ids is not None else [None] * len(probs)
        known = [(p, i) for p, i in zip(probs, ids) if p is not None]
        self.total += len(probs)
        self.unknown += len(probs) - len(known)
        self.max_people = max(self.max_people, len(known))
        if known:
            self.frame_shares.append(float(np.mean([p for p, _ in known])))
            self.frame_n.append(len(known))
        for p, i in known:
            if i is None:
                self.has_ids = False
                continue
            self.y[i] = self.y.get(i, 0.0) + p
            self.m[i] = self.m.get(i, 0) + 1

    def cluster_interval(self, z: float = 1.96):
        """(share, lo, hi, G, fragmentation) from the track-clustered ratio estimator."""
        ids = list(self.m)
        n = len(ids)
        g = max(min(n, self.max_people), 1)
        if n < 2 or g < 2:
            return None
        y = np.array([self.y[i] for i in ids]); m = np.array([self.m[i] for i in ids], float)
        r = y.sum() / m.sum()
        var = n / (n - 1) * np.sum((y - r * m) ** 2) / m.sum() ** 2
        frag = n / g
        var *= frag
        half = t_quantile(_norm_cdf(z), g - 1) * float(np.sqrt(var))
        return float(r), float(max(0.0, r - half)), float(min(1.0, r + half)), g, frag

    def result(self, min_group: int, max_ci_width_pct: float, z: float = 1.96) -> Dict[str, Optional[float]]:
        out = {"pct": None, "ci_low": None, "ci_high": None, "uncertain": 1, "ci_method": None,
               "fragmentation": None,
               "unknown_pct": round(100 * self.unknown / self.total, 1) if self.total else None}
        if not self.frame_shares:
            return out
        n_eff = float(np.mean(self.frame_n))
        # ratio estimator (person-observation weighted), the same estimand as the published share
        share = float(np.sum(np.asarray(self.frame_shares) * np.asarray(self.frame_n)) / np.sum(self.frame_n))
        cl = self.cluster_interval(z) if self.has_ids else None
        if cl is not None:
            share, lo, hi, _, frag = cl
            out["ci_method"], out["fragmentation"] = "cluster", round(frag, 2)
        else:
            lo, hi = wilson_interval(share, n_eff, z)
            out["ci_method"] = "wilson"
        out["pct"] = round(100 * share, 1)
        out["ci_low"], out["ci_high"] = round(100 * lo, 1), round(100 * hi, 1)
        out["uncertain"] = int(n_eff < min_group or (hi - lo) * 100 > max_ci_width_pct)
        return out


def _norm_cdf(z: float) -> float:
    import math
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def t_quantile(p: float, df: float) -> float:
    """Student-t quantile without SciPy (exact for df 1 and 2, Cornish-Fisher above)."""
    import math
    from statistics import NormalDist
    if df <= 1:
        return math.tan(math.pi * (p - 0.5))
    if df <= 2:
        a = 4 * p * (1 - p)
        return (2 * p - 1) * math.sqrt(2 / a)
    x = NormalDist().inv_cdf(p)
    g1 = (x ** 3 + x) / 4
    g2 = (5 * x ** 5 + 16 * x ** 3 + 3 * x) / 96
    g3 = (3 * x ** 7 + 19 * x ** 5 + 17 * x ** 3 - 15 * x) / 384
    g4 = (79 * x ** 9 + 776 * x ** 7 + 1482 * x ** 5 - 1920 * x ** 3 - 945 * x) / 92160
    return x + g1 / df + g2 / df ** 2 + g3 / df ** 3 + g4 / df ** 4


def ar1_neff(x: Sequence[float]) -> Optional[float]:
    """Effective sample size of a series with lag-1 autocorrelation rho: n(1-rho)/(1+rho)."""
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    n = len(x)
    if n < 3 or np.std(x) == 0:
        return float(n) if n else None
    xc = x - x.mean()
    rho = float(np.sum(xc[1:] * xc[:-1]) / np.sum(xc * xc))
    rho = min(max(rho, 0.0), 0.95)
    return float(n * (1 - rho) / (1 + rho))


# ------------------------------------------------------------ accessibility

def in_regions(p: PersonFeatures, regions: Sequence[Sequence[float]]) -> bool:
    """regions: list of [x0, y0, x1, y1] (0..1 of the image) or [cam, x0, y0, x1, y1]."""
    for r in regions or []:
        cam, box = (int(r[0]), r[1:]) if len(r) == 5 else (0, r)
        if p.cam == cam and box[0] <= p.x_norm <= box[2] and box[1] <= p.y_norm <= box[3]:
            return True
    return False


def personal_head_threshold(pitch_obs: Sequence[float], global_thr: float, cfg: Dict) -> float:
    """Lower the head-up threshold for someone whose usual head height is low.

    Uses the person's own upper-quartile head height during this session as
    their "looking up" reference. Never raises the threshold above the global one.
    """
    acc = cfg.get("accessibility", {})
    if not acc.get("personal_reference", True) or len(pitch_obs) < acc.get("personal_min_obs", 20):
        return global_thr
    personal_up = float(np.percentile(pitch_obs, 75))
    lowered = min(global_thr, personal_up - acc.get("personal_margin", 0.15))
    return float(max(acc.get("personal_floor", 0.1), lowered))
