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
    return 1.0 / (1.0 + math.exp(-x))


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
    """Accumulates probability-weighted shares for one indicator over a minute."""

    def __init__(self):
        self.frame_shares: List[float] = []
        self.frame_n: List[int] = []
        self.unknown = 0
        self.total = 0

    def add_frame(self, probs: Iterable[Optional[float]]):
        probs = list(probs)
        known = [p for p in probs if p is not None]
        self.total += len(probs)
        self.unknown += len(probs) - len(known)
        if known:
            self.frame_shares.append(float(np.mean(known)))
            self.frame_n.append(len(known))

    def result(self, min_group: int, max_ci_width_pct: float, z: float = 1.96) -> Dict[str, Optional[float]]:
        out = {"pct": None, "ci_low": None, "ci_high": None, "uncertain": 1,
               "unknown_pct": round(100 * self.unknown / self.total, 1) if self.total else None}
        if not self.frame_shares:
            return out
        n_eff = float(np.mean(self.frame_n))
        share = float(np.mean(self.frame_shares))
        lo, hi = wilson_interval(share, n_eff, z)
        out["pct"] = round(100 * share, 1)
        out["ci_low"], out["ci_high"] = round(100 * lo, 1), round(100 * hi, 1)
        out["uncertain"] = int(n_eff < min_group or (hi - lo) * 100 > max_ci_width_pct)
        return out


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
