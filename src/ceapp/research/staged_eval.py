"""Scoring for the staged multi-camera test (docs/multicamera_test_plan.md).

Question it answers: does fusing several cameras find more of the people who are really
there (especially at the back and behind others) than the best single camera, without
counting anyone twice?

Inputs, both anonymous:
- a SEAT SHEET written by hand before each scenario: seat_id, x_m, y_m (room metres,
  y = distance from the board), occupied (0/1), blocked (0/1 = someone sits right in
  front of this seat as seen from the front camera; blank if not planned); optional
  from_s, to_s = seconds from the start when the seat is occupied (late arrivals, people
  leaving early, seat swaps in a mock lecture); blank = the whole run;
- POINTS logged by staged_multicam_test.py: per analysed frame, the room position of
  every person found by each camera alone and by the fused result. No images, no
  identities, nothing that links a point to a volunteer.

Per source (cam0, cam1, ..., fused), with the same matching rule for every source:
- recall: occupied seats with a found person within match_radius_m (one-to-one, nearest first)
- recall by band: front / middle / back (by y_m), and on BLOCKED seats
- duplicates per 100 occupied seats: a second person matched to an already-found seat
  (the double-counting risk of fusion)
- spurious per 100: found people not near any occupied seat
- count error: found people - occupied seats, per frame (mean and mean absolute)
- localisation: median and 90th percentile distance to the matched seat (m)
"""

from __future__ import annotations

import csv
from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np


def load_seats(path) -> List[Dict]:
    seats = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if str(r.get("occupied", "1")).strip() in ("0", ""):
                continue
            b = str(r.get("blocked", "")).strip()
            fr, to = str(r.get("from_s") or "").strip(), str(r.get("to_s") or "").strip()
            seats.append({"seat_id": r.get("seat_id", str(len(seats))), "x": float(r["x_m"]), "y": float(r["y_m"]),
                          "blocked": None if b == "" else b == "1",
                          "from": float(fr) if fr else None, "to": float(to) if to else None})
    if not seats:
        raise ValueError(f"{path}: no occupied seats")
    return seats


def load_points(path) -> Dict[str, Dict[float, List]]:
    """points CSV (t_s, source, x_m, y_m) -> {source: {t: [(x, y), ...]}}. A frame where a
    source found nobody is written as a row with empty x_m/y_m so it still counts."""
    out: Dict[str, Dict[float, List]] = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            fr = out[r["source"]][float(r["t_s"])]
            if r["x_m"] != "":
                fr.append((float(r["x_m"]), float(r["y_m"])))
    return out


def occupied_at(seat: Dict, t: float) -> bool:
    return (seat.get("from") is None or t >= seat["from"]) and (seat.get("to") is None or t < seat["to"])


def _band(y: float, front_until: float, middle_until: float) -> str:
    return "front" if y < front_until else "middle" if y < middle_until else "back"


def score_source(frames: Dict[float, List], seats: List[Dict], match_radius_m: float = 0.6,
                 front_until: float = 4.0, middle_until: float = 7.0) -> Dict[str, Optional[float]]:
    S_all = np.array([[s["x"], s["y"]] for s in seats])
    bands = [_band(s["y"], front_until, middle_until) for s in seats]
    hit = np.zeros(len(seats))
    present = np.zeros(len(seats))
    n = dup = spur = 0
    err, abserr, loc = [], [], []
    for t, pts in sorted(frames.items()):
        act = np.array([occupied_at(s, t) for s in seats])
        if not act.any():
            continue
        idx = np.where(act)[0]
        S = S_all[idx]
        present[idx] += 1
        n += 1
        taken = set()
        cand = []
        for k, (x, y) in enumerate(pts):
            d = np.linalg.norm(S - np.array([x, y]), axis=1)
            for j in np.where(d <= match_radius_m)[0]:
                cand.append((float(d[j]), k, int(idx[j])))
        cand.sort()
        used = set()
        for d, k, j in cand:                       # one-to-one, nearest first
            if k in used or j in taken:
                continue
            used.add(k); taken.add(j); hit[j] += 1; loc.append(d)
        for k, (x, y) in enumerate(pts):
            if k in used:
                continue
            dmin = float(np.min(np.linalg.norm(S - np.array([x, y]), axis=1)))
            if dmin <= match_radius_m:
                dup += 1                          # near a seat that already has its person
            else:
                spur += 1
        err.append(len(pts) - len(idx)); abserr.append(abs(len(pts) - len(idx)))
    if n == 0:
        return {"frames": 0}
    T = float(present.sum())
    rec = np.where(present > 0, hit / np.maximum(present, 1), np.nan)

    def mean_where(mask):
        mask = np.asarray(mask, bool)
        mask = mask & (present > 0)
        return round(float(np.average(rec[mask], weights=present[mask])), 3) if mask.any() else None
    blocked = [s["blocked"] for s in seats]
    return {
        "frames": n, "occupied": len(seats), "mean_present": round(T / n, 1),
        "recall": round(float(hit.sum() / T), 3),
        "recall_front": mean_where([b == "front" for b in bands]),
        "recall_middle": mean_where([b == "middle" for b in bands]),
        "recall_back": mean_where([b == "back" for b in bands]),
        "recall_blocked": mean_where([b is True for b in blocked]),
        "duplicates_per_100": round(100 * dup / T, 2),
        "spurious_per_100": round(100 * spur / T, 2),
        "count_bias": round(float(np.mean(err)), 2),
        "count_mae": round(float(np.mean(abserr)), 2),
        "loc_median_m": round(float(np.median(loc)), 3) if loc else None,
        "loc_p90_m": round(float(np.percentile(loc, 90)), 3) if loc else None,
    }


def compare(points: Dict[str, Dict[float, List]], seats: List[Dict], **kw) -> Dict[str, Dict]:
    """Score every source; add 'best_single' = the single camera with the highest recall."""
    res = {src: score_source(fr, seats, **kw) for src, fr in points.items()}
    singles = {k: v for k, v in res.items() if k.startswith("cam") and v.get("frames")}
    if singles:
        best = max(singles, key=lambda k: singles[k]["recall"])
        res["best_single"] = dict(singles[best], source=best)
    return res


# Pre-registered criteria (PROPOSED; to be agreed with the supervisor BEFORE the real test).
# The front camera (cam0) is the baseline: it is the one camera every classroom has.
CRITERIA = {
    "min_gain_vs_front_back_or_blocked": 0.10,  # fused recall on back OR blocked seats >= front camera + 0.10
    "max_loss_vs_best_single": 0.01,            # fused overall recall not worse than the best single camera
    "max_duplicates_per_100": 2.0,              # fusion must not double count more than 2 per 100 seats
    "max_abs_count_bias": 1.0,                  # mean count error within +-1 person
}


def verdict(res: Dict[str, Dict]) -> Dict[str, object]:
    f, front, best = res.get("fused"), res.get("cam0"), res.get("best_single")
    if not f or not front or not best:
        return {"checked": False, "why": "needs a fused result and the front camera (cam0)"}

    def gain(key):
        return None if f.get(key) is None or front.get(key) is None else round(f[key] - front[key], 3)
    g_back, g_blk = gain("recall_back"), gain("recall_blocked")
    gains = [g for g in (g_back, g_blk) if g is not None]
    return {
        "checked": True,
        "gain_vs_front_back": g_back, "gain_vs_front_blocked": g_blk,
        "coverage_gain_ok": bool(gains) and max(gains) >= CRITERIA["min_gain_vs_front_back_or_blocked"],
        "not_worse_than_best_single": f["recall"] >= best["recall"] - CRITERIA["max_loss_vs_best_single"],
        "duplicates_ok": f["duplicates_per_100"] <= CRITERIA["max_duplicates_per_100"],
        "count_ok": abs(f["count_bias"]) <= CRITERIA["max_abs_count_bias"],
    }


def coverage(seats: List[Dict], homographies: List[np.ndarray], image_sizes: List[tuple],
             margin_px: float = 20.0) -> Dict[str, List[int]]:
    """Which cameras can see each seat, from the floor calibration alone (before test day).
    homographies: image -> room; a seat is projected back into each image and counted as
    visible if it falls inside the frame (with a margin). Occlusion is NOT modelled: this
    finds blind spots and overlap, not who will be hidden behind whom."""
    out = {}
    for s in seats:
        cams = []
        for c, (h, (w, hgt)) in enumerate(zip(homographies, image_sizes)):
            v = np.linalg.inv(h) @ np.array([s["x"], s["y"], 1.0])
            if abs(v[2]) < 1e-12:          # (a homography's overall sign is arbitrary)
                continue
            u, w_ = v[0] / v[2], v[1] / v[2]
            if margin_px <= u <= w - margin_px and margin_px <= w_ <= hgt - margin_px:
                cams.append(c)
        out[s["seat_id"]] = cams
    return out
