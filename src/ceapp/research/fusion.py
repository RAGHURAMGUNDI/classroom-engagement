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


def project(people: List[PersonFeatures], h: Optional[np.ndarray]) -> None:
    if h is None:
        return
    for p in people:
        p.room = to_room(h, seat_point(p))


def fuse(views: List[List[PersonFeatures]], radius_m: float, main_cam: int = 0,
         max_main_occlusion: float = 0.5) -> List[PersonFeatures]:
    """Merge people seen by several cameras. Each list = one camera's people (with .room set).

    Views from the main (front) camera are used whenever they are usable
    (occlusion <= max_main_occlusion), so a person's view does not flip between
    cameras from frame to frame; otherwise the best-quality view wins. A view
    within radius_m of an accepted person from a DIFFERENT camera is the same
    person and is dropped. People without room coordinates pass through unchanged.
    """
    with_room = [p for v in views for p in v if p.room is not None]
    without = [p for v in views for p in v if p.room is None]
    with_room.sort(key=lambda p: (0 if p.cam == main_cam and p.occlusion <= max_main_occlusion else 1, -p.quality))
    accepted: List[PersonFeatures] = []
    for p in with_room:
        match = None
        for a in accepted:
            if a.cam != p.cam and np.linalg.norm(a.room - p.room) <= radius_m:
                match = a
                break
        if match is None:
            accepted.append(p)
        else:
            match.n_views += 1
    return accepted + without


def fusion_stats(people: List[PersonFeatures]) -> Dict[str, float]:
    if not people:
        return {"occlusion_pct": None, "multi_view_pct": None}
    return {"occlusion_pct": round(100 * float(np.mean([p.occlusion for p in people])), 1),
            "multi_view_pct": round(100 * float(np.mean([p.n_views > 1 for p in people])), 1)}
