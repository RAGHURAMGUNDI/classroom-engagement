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

Accessibility: when a body part is not visible (occluded, out of frame, or a
person without that limb), the related feature is UNKNOWN (None), never
"no". A person is never marked as not participating because a limb is missing.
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
    center: np.ndarray            # shoulder midpoint (x, y) in image pixels
    shoulder_width: float
    conf_mean: float              # mean confidence over upper-body points
    missing_share: float          # share of upper-body points below threshold
    facing_front: Optional[bool]
    head_up: Optional[bool]
    upright: Optional[bool]
    hand_raised: Optional[bool]   # None = arms not measurable (not the same as "down")
    keypoints: np.ndarray         # kept in memory only (for movement/actions), never stored
    visible: np.ndarray           # boolean mask of reliable points
    scores: Optional[np.ndarray] = None
    pitch: Optional[float] = None         # nose height above shoulders, in shoulder-widths
    yaw: Optional[float] = None           # sideways head offset (0 = facing camera)
    cam: int = 0                          # which camera saw this person
    frame_hw: tuple = (720, 1280)
    room: Optional[np.ndarray] = None     # (x, depth) metres from board, if calibrated
    room_cov: Optional[np.ndarray] = None # 2x2 position uncertainty (m^2) of `room`
    occlusion: float = 0.0                # share of upper-body box covered by someone nearer
    n_views: int = 1                      # cameras that saw this person (fusion)
    excluded: bool = False                # in an accessibility-excluded region
    is_teacher: bool = False

    # Tracking uses room coordinates when available, image coordinates otherwise.
    @property
    def track_center(self) -> np.ndarray:
        return self.room if self.room is not None else self.center

    @property
    def track_scale(self) -> float:
        return 0.40 if self.room is not None else self.shoulder_width  # ~shoulder width in metres

    @property
    def y_norm(self) -> float:
        return float(self.center[1] / max(self.frame_hw[0], 1))

    @property
    def x_norm(self) -> float:
        return float(self.center[0] / max(self.frame_hw[1], 1))

    @property
    def quality(self) -> float:
        """How good this view is: confident, complete and not hidden."""
        return self.conf_mean * (1 - self.missing_share) * (1 - self.occlusion)

    def upper_bbox(self) -> Optional[np.ndarray]:
        pts = self.keypoints[UPPER_BODY][self.visible[UPPER_BODY]]
        if len(pts) < 2:
            return None
        pad = 0.25 * self.shoulder_width
        return np.array([pts[:, 0].min() - pad, pts[:, 1].min() - pad,
                         pts[:, 0].max() + pad, pts[:, 1].max() + pad])


def person_features(kp: np.ndarray, sc: np.ndarray, cfg: Dict, cam: int = 0,
                    frame_hw=(720, 1280)) -> Optional[PersonFeatures]:
    """Return features for one person, or None if key points are missing."""
    f = cfg["features"]
    thr = f["keypoint_conf"]
    sc = np.asarray(sc, dtype=float)
    vis = sc >= thr

    # Both shoulders are required: they give us the scale and the body centre.
    if not (vis[L_SH] and vis[R_SH]):
        return None
    ls, rs = kp[L_SH], kp[R_SH]
    sw = float(np.linalg.norm(ls - rs))
    if sw < 4:  # too small to measure reliably
        return None
    mid_sh = (ls + rs) / 2

    conf_mean = float(np.mean(sc[UPPER_BODY]))
    missing_share = float(np.mean(~vis[UPPER_BODY]))

    # Head up / down: how far the nose is above the shoulder line (image y grows downwards).
    head_up, pitch = None, None
    if vis[NOSE]:
        pitch = float((mid_sh[1] - kp[NOSE][1]) / sw)
        head_up = bool(pitch >= f["head_up_ratio"])

    # Facing front: is the nose centred between the ears? If one ear is hidden
    # while the face is visible, the head is turned. Fall back to shoulders.
    facing, yaw = None, None
    if vis[NOSE]:
        if vis[L_EAR] and vis[R_EAR]:
            ear_mid = (kp[L_EAR] + kp[R_EAR]) / 2
            ear_w = abs(kp[L_EAR][0] - kp[R_EAR][0]) + 1e-6
            yaw = float((kp[NOSE][0] - ear_mid[0]) / ear_w)
            facing = bool(abs(yaw) <= f["facing_yaw_max"])
        elif bool(vis[L_EAR]) != bool(vis[R_EAR]) and (vis[L_EYE] or vis[R_EYE]):
            yaw = 0.5 if vis[R_EAR] else -0.5  # turned towards the hidden ear's side
            facing = False
        else:
            yaw = float((kp[NOSE][0] - mid_sh[0]) / sw)
            facing = bool(abs(yaw) <= f["facing_yaw_max"])

    # Upright: only when hips are visible and the torso geometry is plausible.
    upright = None
    if vis[L_HIP] and vis[R_HIP]:
        mid_hip = (kp[L_HIP] + kp[R_HIP]) / 2
        dx, dy = mid_sh[0] - mid_hip[0], mid_hip[1] - mid_sh[1]
        torso_ratio = math.hypot(dx, dy) / sw
        if dy > 0 and 0.6 <= torso_ratio <= 3.5:  # outside this, do not guess
            tilt = math.degrees(math.atan2(abs(dx), dy))
            upright = bool(tilt <= f["upright_max_tilt_deg"])

    # Hand raised: either arm counts. If no arm is measurable -> unknown.
    hand: Optional[bool] = None
    if vis[NOSE]:
        arms = []
        for wr, el, sh in ((L_WR, L_EL, L_SH), (R_WR, R_EL, R_SH)):
            if vis[wr] and vis[el]:
                arms.append(bool(kp[wr][1] < kp[NOSE][1] and kp[el][1] < kp[sh][1]))
        if arms:
            hand = any(arms)

    return PersonFeatures(
        center=mid_sh, shoulder_width=sw, conf_mean=conf_mean, missing_share=missing_share,
        facing_front=facing, head_up=head_up, upright=upright, hand_raised=hand,
        keypoints=np.asarray(kp, dtype=float).copy(), visible=vis.copy(), scores=sc.copy(),
        pitch=pitch, yaw=yaw, cam=cam, frame_hw=tuple(frame_hw),
    )


def movement(prev: PersonFeatures, cur: PersonFeatures, dt: float) -> Optional[float]:
    """Average upper-body point movement, in shoulder-widths per second.

    Only compared within the same camera (pixels from two cameras do not match).
    """
    if dt <= 0 or prev.cam != cur.cam:
        return None
    both = prev.visible[UPPER_BODY] & cur.visible[UPPER_BODY]
    if both.sum() < 3:
        return None
    d = np.linalg.norm(cur.keypoints[UPPER_BODY][both] - prev.keypoints[UPPER_BODY][both], axis=1)
    sw = (prev.shoulder_width + cur.shoulder_width) / 2
    return float(min(np.mean(d) / sw / dt, 2.0))  # cap: big jumps are usually tracking errors
