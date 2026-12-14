"""Per-student posture records linked by seat, for consenting students only."""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


class IndividualConfigError(RuntimeError):
    pass


@dataclass
class Seat:
    seat_id: str
    cam: int
    box: tuple            # x0, y0, x1, y1 in image pixels of that camera


@dataclass
class _Acc:
    roll: str
    seat: str
    seen_s: float = 0.0
    measurable_s: float = 0.0
    front_s: float = 0.0
    down_s: float = 0.0
    down_run_s: float = 0.0
    episodes: int = 0
    longest_down_s: float = 0.0
    widths: List[float] = field(default_factory=list)


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        return [{k.strip(): (v or "").strip() for k, v in r.items()} for r in csv.DictReader(f)]


def load_individual(cfg: Dict, base: Path) -> Optional["IndividualRecorder"]:
    """Build the recorder if (and only if) the module is enabled AND its safeguards are filled in."""
    ic = cfg.get("individual") or {}
    if not ic.get("enabled", False):
        return None
    missing = [k for k in ("ethics_approval_ref", "consent_csv", "seat_map_csv") if not ic.get(k)]
    if missing:
        raise IndividualConfigError("individual.enabled is true but these are missing: " + ", ".join(missing) +
                                    ". The module needs the ethics approval reference, the consent list and the seat map.")
    consent = _read_csv(base / ic["consent_csv"])
    seats = _read_csv(base / ic["seat_map_csv"])
    roll_by_seat = {}
    for r in consent:
        if r.get("consented", "").lower() in ("yes", "y", "true", "1") and r.get("seat_id") and r.get("roll_number"):
            roll_by_seat[r["seat_id"]] = r["roll_number"]
    seat_objs = [Seat(s["seat_id"], int(s.get("cam") or 0), tuple(float(s[k]) for k in ("x0", "y0", "x1", "y1")))
                 for s in seats]
    if not roll_by_seat:
        raise IndividualConfigError("No consenting students in the consent list: nothing would be recorded.")
    return IndividualRecorder(ic, seat_objs, roll_by_seat)


class IndividualRecorder:
    """Assigns each detected (non-teacher) person to the seat box that contains their shoulder
    midpoint. Seats with no consenting student are ignored on the spot: nothing about them is
    kept. For consenting students it accumulates, per session:

      seen          seconds the seat was occupied and the person was detected
      measurable    seconds their head direction could be measured reliably
      toward front  seconds with the head up AND pointing toward the front camera
      head down     seconds with the head down; runs >= long_head_down_s count as an episode
                    ("long head-down: possibly resting or reading - check", never "sleeping")
      reliability   from the person's size in the image (shoulder width in pixels)
    """

    def __init__(self, ic: Dict, seats: List[Seat], roll_by_seat: Dict[str, str]):
        self.ic = ic
        self.seats = seats
        self.roll_by_seat = roll_by_seat
        self.long_down_s = float(ic.get("long_head_down_s", 180))
        self.min_width_px = float(ic.get("min_shoulder_px", 18))
        self.acc: Dict[str, _Acc] = {s: _Acc(roll, s) for s, roll in roll_by_seat.items()}
        self._last_t: Optional[float] = None

    def seat_of(self, p) -> Optional[str]:
        x, y = float(p.center[0]), float(p.center[1])
        best, best_area = None, None
        for s in self.seats:
            if s.cam != getattr(p, "cam", 0):
                continue
            x0, y0, x1, y1 = s.box
            if x0 <= x <= x1 and y0 <= y <= y1:
                area = (x1 - x0) * (y1 - y0)
                if best is None or area < best_area:
                    best, best_area = s.seat_id, area
        return best

    def update(self, t: float, people) -> None:
        dt = 0.0 if self._last_t is None else max(0.0, min(t - self._last_t, 10.0))
        self._last_t = t
        if dt == 0.0:
            return
        seen_now = set()
        for p in people:
            if getattr(p, "is_teacher", False):
                continue
            seat = self.seat_of(p)
            if seat is None or seat not in self.acc or seat in seen_now:
                continue                                   # non-consenting seat: discarded here
            seen_now.add(seat)
            a = self.acc[seat]
            a.seen_s += dt
            a.widths.append(float(p.shoulder_width))
            measurable = p.head_up is not None and p.shoulder_width >= self.min_width_px
            if not measurable:
                continue
            a.measurable_s += dt
            if p.head_up and p.facing_front:
                a.front_s += dt
            if p.head_up is False:
                a.down_s += dt
                a.down_run_s += dt
                a.longest_down_s = max(a.longest_down_s, a.down_run_s)
                if a.down_run_s >= self.long_down_s and a.down_run_s - dt < self.long_down_s:
                    a.episodes += 1
            else:
                a.down_run_s = 0.0
        for seat, a in self.acc.items():                  # absent or unmeasured breaks a head-down run
            if seat not in seen_now:
                a.down_run_s = 0.0

    @staticmethod
    def _reliability(widths: List[float]) -> str:
        if not widths:
            return "not seen"
        w = float(np.median(widths))
        return "good" if w >= 40 else "fair" if w >= 20 else "low"

    def rows(self) -> List[Dict]:
        out = []
        for a in sorted(self.acc.values(), key=lambda a: a.roll):
            share = a.front_s / a.measurable_s if a.measurable_s >= 60 else None
            rel = self._reliability(a.widths)
            note = []
            if a.measurable_s < 0.5 * a.seen_s:
                note.append("head direction measurable less than half the time")
            if rel == "low":
                note.append("small in the image (far from the camera): treat with caution")
            if share is None:
                note.append("too little measurable time for a share")
            out.append({
                "roll_number": a.roll, "seat_id": a.seat,
                "minutes_seen": round(a.seen_s / 60, 1), "minutes_measurable": round(a.measurable_s / 60, 1),
                "pct_head_toward_front": None if share is None else round(100 * share, 1),
                "minutes_head_down": round(a.down_s / 60, 1),
                "long_head_down_episodes": a.episodes, "longest_head_down_min": round(a.longest_down_s / 60, 1),
                "reliability": rel, "notes": "; ".join(note),
            })
        return out

    def write(self, out_dir: Path, session_id) -> Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(out_dir, 0o700)
        except OSError:
            pass
        path = out_dir / f"session_{session_id}_individual.csv"
        rows = self.rows()
        with open(path, "w", newline="", encoding="utf-8") as f:
            f.write(f"# Observable posture only (head direction), NOT focus or attention. Ethics ref: "
                    f"{self.ic.get('ethics_approval_ref')}. Consenting students only.\n")
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["roll_number"])
            w.writeheader()
            w.writerows(rows)
        os.chmod(path, 0o600)
        return path


def purge_old(out_dir: Path, retention_days: float) -> int:
    """Delete individual records older than the approved retention period."""
    if not out_dir.exists():
        return 0
    cutoff = time.time() - retention_days * 86400
    n = 0
    for f in out_dir.glob("session_*_individual.csv"):
        if f.stat().st_mtime < cutoff:
            f.unlink()
            n += 1
    return n
