"""F2: occlusion-aware multi-camera fusion.

Occlusion (single camera)
- For each person, how much of their upper body is covered by the box of
  someone nearer the camera (nearer = lower in the image for a front camera).
- Heavily hidden people still count as present, but their posture features are
  treated as less reliable, and the dashboard reports how much of the class
  was hidden.

Fusion (several cameras)
- Each camera is calibrated once with 4 floor points: where they are in the
  image and where they are in the room (metres; x across, y = distance from
  the board). That gives a homography from image to room.
- People are projected to room coordinates using their shoulder midpoint
  lowered by ~1.6 shoulder-widths (roughly the seat), then views from
  different cameras closer than `fusion_radius_m` are the same person.
- For each person the least-occluded, most confident view is kept. Nobody is
  identified: matching is purely geometric and lasts one frame.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from ..features import PersonFeatures


def homography_from_points(image_pts: Sequence[Sequence[float]], room_pts: Sequence[Sequence[float]]) -> np.ndarray:
    """Direct linear transform from >= 4 point pairs (image pixels -> room metres)."""
    src, dst = np.asarray(image_pts, float), np.asarray(room_pts, float)
    if len(src) < 4 or len(src) != len(dst):
        raise ValueError("Need at least 4 matching image/room points")
    rows = []
    for (x, y), (u, v) in zip(src, dst):
        rows.append([-x, -y, -1, 0, 0, 0, u * x, u * y, u])
        rows.append([0, 0, 0, -x, -y, -1, v * x, v * y, v])
    _, _, vt = np.linalg.svd(np.asarray(rows))
    h = vt[-1].reshape(3, 3)
    return h / h[2, 2]


def to_room(h: np.ndarray, pt: Sequence[float]) -> np.ndarray:
    v = h @ np.array([pt[0], pt[1], 1.0])
    return v[:2] / v[2]


def seat_point(p: PersonFeatures) -> np.ndarray:
    """Approximate floor/seat point below the shoulders, in image pixels."""
    return np.array([p.center[0], p.center[1] + 1.6 * p.shoulder_width])


def _cover_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """Share of box a covered by box b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
    return float(ix * iy / area)


def estimate_occlusion(people: List[PersonFeatures]) -> None:
    """Set p.occlusion for people seen by ONE camera (in place)."""
    boxes = [p.upper_bbox() for p in people]
    for i, p in enumerate(people):
        if boxes[i] is None:
            p.occlusion = max(p.occlusion, p.missing_share)
            continue
        cover = 0.0
        for j, q in enumerate(people):
            if i == j or boxes[j] is None:
                continue
            if q.center[1] > p.center[1]:  # q is nearer the (front) camera
                cover = max(cover, _cover_fraction(boxes[i], boxes[j]))
        # A person also counts as partly hidden if many of their points are missing.
        p.occlusion = float(min(1.0, max(cover, 0.5 * p.missing_share)))


def homography_jacobian(h: np.ndarray, pt: Sequence[float]) -> np.ndarray:
    """d(room)/d(image pixel) at an image point (2x2)."""
    x, y = float(pt[0]), float(pt[1])
    v = h @ np.array([x, y, 1.0])
    w = v[2]
    J = np.empty((2, 2))
    for r in range(2):
        J[r, 0] = (h[r, 0] * w - v[r] * h[2, 0]) / w ** 2
        J[r, 1] = (h[r, 1] * w - v[r] * h[2, 1]) / w ** 2
    return J


def project(people: List[PersonFeatures], h: Optional[np.ndarray], pixel_sigma: float = 5.0,
            seat_sigma_m: float = 0.15) -> None:
    """Room position of each person plus its uncertainty.

    pixel_sigma: combined pixel error of the calibration and of the seat-point guess
    (shoulders + 1.6 shoulder widths), propagated through the homography; far from the
    camera one pixel is many centimetres. seat_sigma_m: extra error of the seat model.
    """
    if h is None:
        return
    for p in people:
        sp = seat_point(p)
        p.room = to_room(h, sp)
        J = homography_jacobian(h, sp)
        p.room_cov = (pixel_sigma ** 2) * (J @ J.T) + (seat_sigma_m ** 2) * np.eye(2)


CHI2_2DOF_99 = 9.21


def fuse(views: List[List[PersonFeatures]], radius_m: float, main_cam: int = 0,
         max_main_occlusion: float = 0.5, gate: float = CHI2_2DOF_99, return_groups: bool = False):
    """Merge people seen by several cameras. Each list = one camera's people (with .room set).

    Matching (review issue 4): cross-camera pairs are scored by the Mahalanobis distance
    of their room positions using both views' uncertainty (room_cov), or by plain distance
    / radius_m when no uncertainty is known. Pairs are accepted from best to worst,
    ONE-TO-ONE (a view can merge with at most one view of each other camera), and only
    within the gate (chi-square 99% for 2 dof). This tolerates calibration error far from
    the camera without merging neighbours that are clearly apart.

    For each merged person the main (front) camera's view is kept when usable
    (occlusion <= max_main_occlusion), so a person's view does not flip between cameras;
    otherwise the best-quality view wins. People without room coordinates pass through.
    """
    with_room = [p for v in views for p in v if p.room is not None]
    without = [p for v in views for p in v if p.room is None]
    pairs = []
    for i, a in enumerate(with_room):
        for j in range(i + 1, len(with_room)):
            b = with_room[j]
            if a.cam == b.cam:
                continue
            d = b.room - a.room
            if a.room_cov is not None and b.room_cov is not None:
                cov = a.room_cov + b.room_cov
                try:
                    m2 = float(d @ np.linalg.solve(cov, d))
                except np.linalg.LinAlgError:
                    continue
                if m2 <= gate:
                    pairs.append((m2 / gate, i, j))
            else:
                dist = float(np.linalg.norm(d))
                if dist <= radius_m:
                    pairs.append((dist / radius_m, i, j))
    pairs.sort()
    group = list(range(len(with_room)))          # union-find over views
    cams_in = [{p.cam} for p in with_room]

    def root(x):
        while group[x] != x:
            group[x] = group[group[x]]
            x = group[x]
        return x

    for _, i, j in pairs:
        ri, rj = root(i), root(j)
        if ri == rj or cams_in[ri] & cams_in[rj]:
            continue                              # one view per camera per person
        group[rj] = ri
        cams_in[ri] |= cams_in[rj]
    members: Dict[int, List[PersonFeatures]] = {}
    for i, p in enumerate(with_room):
        members.setdefault(root(i), []).append(p)
    out, groups = [], []
    for ms in members.values():
        ms.sort(key=lambda p: (0 if p.cam == main_cam and p.occlusion <= max_main_occlusion else 1, -p.quality))
        best = ms[0]
        best.n_views = len(ms)
        out.append(best)
        groups.append(ms)
    if return_groups:
        return out + without, groups + [[p] for p in without]
    return out + without


def calibration_report(image_pts, room_pts) -> Dict[str, Optional[float]]:
    """Quality of a floor calibration. With 4 points the fit is exact and says nothing,
    so use 6 or more: reports the fit error and the leave-one-out error (metres), i.e.
    how far off a point NOT used for fitting lands. Use the LOO error to set
    room.calibration_pixel_sigma / check fusion."""
    src, dst = np.asarray(image_pts, float), np.asarray(room_pts, float)
    h = homography_from_points(src, dst)
    fit = [float(np.linalg.norm(to_room(h, s) - d)) for s, d in zip(src, dst)]
    loo = []
    if len(src) >= 5:
        for k in range(len(src)):
            keep = [i for i in range(len(src)) if i != k]
            hk = homography_from_points(src[keep], dst[keep])
            loo.append(float(np.linalg.norm(to_room(hk, src[k]) - dst[k])))
    return {"n_points": len(src), "fit_rmse_m": float(np.sqrt(np.mean(np.square(fit)))),
            "loo_rmse_m": float(np.sqrt(np.mean(np.square(loo)))) if loo else None}


def fusion_stats(people: List[PersonFeatures]) -> Dict[str, float]:
    if not people:
        return {"occlusion_pct": None, "multi_view_pct": None}
    return {"occlusion_pct": round(100 * float(np.mean([p.occlusion for p in people])), 1),
            "multi_view_pct": round(100 * float(np.mean([p.n_views > 1 for p in people])), 1)}


# ------------------------------------------------------------ time alignment

def sync_signal(people_per_frame: List[List[PersonFeatures]]) -> np.ndarray:
    """Per-frame class signal that every camera sees: mean head height (pitch) of the
    people visible in that frame. Collective changes (everyone looks up at a new slide,
    or a deliberate sync gesture at the start) show up in all cameras at once."""
    out = []
    for ppl in people_per_frame:
        vals = [p.pitch for p in ppl if p.pitch is not None and not p.is_teacher]
        out.append(float(np.mean(vals)) if vals else np.nan)
    return np.asarray(out, float)


def estimate_time_offset(sig_ref: np.ndarray, sig_other: np.ndarray, dt: float, max_lag_s: float = 5.0):
    """Offset (s) such that sig_other(t + offset) best matches sig_ref(t), by
    cross-correlation of the first differences (removes slow drifts). Returns
    (offset_s, peak_correlation, second_best_ratio). Positive = the other camera
    shows events later. If the second-best ratio is 0.6 or more, or the peak
    correlation is below 0.15, the estimate is not trustworthy: use a deliberate
    sync event instead.
    """
    a = np.diff(np.asarray(sig_ref, float))
    b = np.diff(np.asarray(sig_other, float))
    max_k = max(1, int(round(max_lag_s / dt)))
    scores = {}
    for k in range(-max_k, max_k + 1):
        if k >= 0:
            x, y = a[: len(a) - k], b[k:]
        else:
            x, y = a[-k:], b[: len(b) + k]
        ok = ~(np.isnan(x) | np.isnan(y))
        if ok.sum() < 20 or np.std(x[ok]) == 0 or np.std(y[ok]) == 0:
            continue
        scores[k] = float(np.corrcoef(x[ok], y[ok])[0, 1])
    if not scores:
        return None, None, None
    best = max(scores, key=scores.get)
    rest = [v for k, v in scores.items() if abs(k - best) > 1]
    ratio = (max(rest) / scores[best]) if rest and scores[best] > 0 else None
    return best * dt, scores[best], ratio


# ------------------------------------------------------------ adaptive fusion (round 6)

def adaptive_fuse(views: List[List[PersonFeatures]], cam_weights: Sequence[float], min_scores: Sequence[float],
                  min_support: float, radius_m: float = 0.45, main_cam: int = 0) -> List[PersonFeatures]:
    """Fusion for 2-3 existing CCTV cameras with camera-specific confidence weighting.

    1. Each camera has its own minimum detection score (a camera that sees the room badly
       needs more evidence before a detection counts).
    2. Views are matched exactly as in fuse() (Mahalanobis gate from each camera's own
       position uncertainty, one view per camera per person).
    3. A person confirmed by two or more cameras is always kept. A person seen by ONE camera
       is kept only if that camera's weight x detection score reaches min_support. This
       suppresses single-view false positives from a weak camera while keeping people only
       one camera can see (occlusion / coverage).
    The weights, thresholds and min_support are fitted on development data only
    (benchmarks/deploy_eval.py) and stored per camera in config.yaml.
    """
    kept = [[p for p in v if p.quality >= (min_scores[c] if c < len(min_scores) else 0.0)] for c, v in enumerate(views)]
    fused, groups = fuse(kept, radius_m, main_cam=main_cam, return_groups=True)
    out = []
    for best, ms in zip(fused, groups):
        if len({m.cam for m in ms}) >= 2:
            out.append(best)
            continue
        m = ms[0]
        w = cam_weights[m.cam] if m.cam < len(cam_weights) else 1.0
        if w * m.quality >= min_support:
            out.append(best)
    return out
