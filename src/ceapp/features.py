"""Per-person, per-frame posture features from upper-body keypoints.

Every rule here is deliberately simple so it can be explained and checked.
Distances are divided by the person's shoulder width, so near and far
students are measured on the same scale.

These are OBSERVABLE BEHAVIOURS, not attention or learning:
- facing_front: head pointed roughly towards the camera (placed near the board)
- head_up:      nose clearly above the shoulder line
- looking_down: head down (writing, reading, laptop or phone all look alike)
- upright:      torso close to vertical (only when hips are visible)
- hand_raised:  a wrist above the nose with the elbow above the shoulder
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np

NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 5, 6, 7, 8, 9, 10, 11, 12
UPPER_BODY = list(range(0, 11))  # nose .. wrists


@dataclass
class PersonFeatures:
    center: np.ndarray            # shoulder midpoint (x, y) in pixels, for tracking/zones
    shoulder_width: float
    conf_mean: float              # mean confidence over upper-body points
    missing_share: float          # share of upper-body points below threshold
    facing_front: Optional[bool]
    head_up: Optional[bool]
    upright: Optional[bool]
    hand_raised: bool
    keypoints: np.ndarray         # kept in memory only (for movement), never stored
    visible: np.ndarray           # boolean mask of reliable points


def person_features(kp: np.ndarray, sc: np.ndarray, cfg: Dict) -> Optional[PersonFeatures]:
    """Return features for one person, or None if key points are missing."""
    f = cfg["features"]
    thr = f["keypoint_conf"]
    vis = np.asarray(sc) >= thr

    # Both shoulders are required: they give us the scale and the body centre.
    if not (vis[L_SH] and vis[R_SH]):
        return None
    ls, rs = kp[L_SH], kp[R_SH]
    sw = float(np.linalg.norm(ls - rs))
    if sw < 4:  # too small to measure reliably
        return None
    mid_sh = (ls + rs) / 2

    upper_conf = sc[UPPER_BODY]
    conf_mean = float(np.mean(upper_conf))
    missing_share = float(np.mean(~vis[UPPER_BODY]))

    # Head up / down: how far the nose is above the shoulder line (image y grows downwards).
    head_up = None
    if vis[NOSE]:
        pitch = (mid_sh[1] - kp[NOSE][1]) / sw
        head_up = bool(pitch >= f["head_up_ratio"])

    # Facing front: is the nose centred between the ears? If one ear is hidden
    # while the face is visible, the head is turned. Fall back to shoulders.
    facing = None
    if vis[NOSE]:
        if vis[L_EAR] and vis[R_EAR]:
            ear_mid = (kp[L_EAR] + kp[R_EAR]) / 2
            ear_w = abs(kp[L_EAR][0] - kp[R_EAR][0]) + 1e-6
            facing = bool(abs(kp[NOSE][0] - ear_mid[0]) / ear_w <= f["facing_yaw_max"])
        elif bool(vis[L_EAR]) != bool(vis[R_EAR]) and (vis[L_EYE] or vis[R_EYE]):
            facing = False
        else:
            facing = bool(abs(kp[NOSE][0] - mid_sh[0]) / sw <= f["facing_yaw_max"])

    # Upright: only measurable when hips are visible (often hidden by desks).
    upright = None
    if vis[L_HIP] and vis[R_HIP]:
        mid_hip = (kp[L_HIP] + kp[R_HIP]) / 2
        dx, dy = mid_sh[0] - mid_hip[0], mid_hip[1] - mid_sh[1]
        if dy > 0:
            tilt = math.degrees(math.atan2(abs(dx), dy))
            upright = bool(tilt <= f["upright_max_tilt_deg"])

    # Hand raised: a wrist above the nose and its elbow above the shoulder.
    hand = False
    if vis[NOSE]:
        for wr, el, sh in ((L_WR, L_EL, L_SH), (R_WR, R_EL, R_SH)):
            if vis[wr] and vis[el] and kp[wr][1] < kp[NOSE][1] and kp[el][1] < kp[sh][1]:
                hand = True

    return PersonFeatures(
        center=mid_sh, shoulder_width=sw, conf_mean=conf_mean, missing_share=missing_share,
        facing_front=facing, head_up=head_up, upright=upright, hand_raised=hand,
        keypoints=kp.copy(), visible=vis.copy(),
    )


def movement(prev: PersonFeatures, cur: PersonFeatures, dt: float) -> Optional[float]:
    """Average upper-body point movement, in shoulder-widths per second."""
    if dt <= 0:
        return None
    both = prev.visible[UPPER_BODY] & cur.visible[UPPER_BODY]
    if both.sum() < 3:
        return None
    d = np.linalg.norm(cur.keypoints[UPPER_BODY][both] - prev.keypoints[UPPER_BODY][both], axis=1)
    sw = (prev.shoulder_width + cur.shoulder_width) / 2
    return float(min(np.mean(d) / sw / dt, 2.0))  # cap: big jumps are usually tracking errors
