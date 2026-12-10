"""F1: context-aware behaviour recognition.

The same posture means different things in different parts of a lecture:
looking down is expected during individual work, turning to a neighbour is
expected during discussion. So each minute gets a lecture PHASE, and the
indicator "phase-consistent posture" measures the share of students whose
posture matches what the phase usually involves.

Phase comes from (in order of preference):
1. a schedule the instructor provides (CSV: start_s,end_s,phase), or
2. inference from class-level signals using transparent rules.

Inferred phases are a hypothesis to be checked against observer coding.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PHASES = ("lecture", "individual_work", "discussion", "qa", "transition")

# What posture is "consistent" with each phase (used for phase_consistent_pct).
EXPECTED = {
    "lecture": "up_facing",          # head up and facing the board
    "qa": "up",                      # head up (looking at the speaker, not necessarily the board)
    "individual_work": "down",       # head down: writing, reading
    "discussion": "not_facing",      # turned towards peers
    "transition": None,              # no expectation
}


class Schedule:
    """Instructor-provided phase schedule."""

    def __init__(self, rows: List[Tuple[float, float, str]]):
        self.rows = sorted(rows)

    @classmethod
    def from_csv(cls, path: Path) -> "Schedule":
        rows = []
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                phase = r["phase"].strip().lower()
                if phase not in PHASES:
                    raise ValueError(f"Unknown phase '{phase}' in {path}. Use one of {PHASES}")
                rows.append((float(r["start_s"]), float(r["end_s"]), phase))
        return cls(rows)

    def phase_at(self, t: float) -> Optional[str]:
        for s, e, p in self.rows:
            if s <= t < e:
                return p
        return None

    def majority(self, t0: float, t1: float, step: float = 5.0) -> Optional[str]:
        votes: Dict[str, int] = {}
        t = t0
        while t < t1:
            p = self.phase_at(t)
            if p:
                votes[p] = votes.get(p, 0) + 1
            t += step
        return max(votes, key=votes.get) if votes else None


def infer_phase(m: Dict, cfg: Dict) -> Tuple[str, float]:
    """Guess the phase from one minute of class-level numbers. Returns (phase, confidence 0..1)."""
    c = cfg.get("context", {})
    up, down, face = m.get("head_up_pct"), m.get("looking_down_pct"), m.get("facing_front_pct")
    hands, move = m.get("hand_raises") or 0, m.get("movement")
    if up is None or face is None:
        return "transition", 0.0
    scores = {
        "individual_work": (down - c.get("work_down_pct", 50)) / 20 if down is not None else -1,
        "discussion": ((c.get("discussion_face_pct", 55) - face) / 20
                       + ((move or 0) - c.get("discussion_move", 0.15)) / 0.1),
        "qa": (hands - c.get("qa_hands", 3)) / 2 + (up - 50) / 50,
        "lecture": min((up - c.get("lecture_up_pct", 60)) / 20, (face - c.get("lecture_face_pct", 60)) / 20),
    }
    best = max(scores, key=scores.get)
    if scores[best] <= 0:
        return "transition", 0.0
    ranked = sorted(scores.values(), reverse=True)
    conf = min(1.0, (ranked[0] - max(ranked[1], 0)) / 1.0 + 0.3)
    return best, round(max(0.0, conf), 2)


class PhaseConsistency:
    """Per-frame counts so the share can be computed for whichever phase the minute ends up with."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.frames: List[Dict[str, float]] = []

    def add_frame(self, states: List[Dict]):
        valid = [s for s in states if s.get("head_up") is not None and s.get("facing_front") is not None
                 and not s.get("excluded")]
        if not valid:
            return
        n = len(valid)
        self.frames.append({
            "up_facing": sum(s["head_up"] and s["facing_front"] for s in valid) / n,
            "up": sum(bool(s["head_up"]) for s in valid) / n,
            "down": sum(not s["head_up"] for s in valid) / n,
            "not_facing": sum(not s["facing_front"] for s in valid) / n,
        })

    def share(self, phase: str) -> Optional[float]:
        key = EXPECTED.get(phase)
        if key is None or not self.frames:
            return None
        return round(100 * sum(f[key] for f in self.frames) / len(self.frames), 1)
