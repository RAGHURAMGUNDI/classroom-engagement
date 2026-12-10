"""Short-lived anonymous tracking.

Why: to smooth posture over a few seconds and to count a hand raise once, we
need to know that a body in this frame is the same body as a moment ago.

Privacy: track IDs are plain counters, based only on position. They are never
saved, never linked to faces or names, and are forgotten a couple of seconds
after a person leaves view. Nothing persists between sessions.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .features import PersonFeatures


@dataclass
class Track:
    tid: int
    last: PersonFeatures
    last_t: float
    history: Deque[Tuple[float, Optional[bool], Optional[bool], Optional[bool]]] = field(default_factory=deque)
    head_hist: Deque[Tuple[float, Optional[bool]]] = field(default_factory=deque)
    stable_head: Optional[bool] = None
    raise_since: Optional[float] = None
    lowered_since: Optional[float] = None
    raise_counted: bool = False


class Tracker:
    def __init__(self, cfg: Dict):
        f = cfg["features"]
        self.timeout = f["track_timeout_s"]
        self.max_jump = f["track_max_jump"]
        self.window = f["smoothing_window_s"]
        self.raise_s = f["hand_raise_seconds"]
        self.tracks: Dict[int, Track] = {}
        self._next = 0

    def update(self, people: List[PersonFeatures], t: float) -> List[Tuple[Track, Optional[PersonFeatures]]]:
        """Match people to existing tracks. Returns (track, previous features) pairs."""
        # Drop tracks not seen recently.
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > self.timeout]:
            del self.tracks[tid]

        # Greedy nearest match, distance measured in shoulder-widths.
        pairs = []
        for i, p in enumerate(people):
            for tid, tr in self.tracks.items():
                d = np.linalg.norm(p.center - tr.last.center) / max(p.shoulder_width, 1.0)
                if d <= self.max_jump:
                    pairs.append((d, i, tid))
        pairs.sort()
        used_p, used_t, out = set(), set(), []
        for d, i, tid in pairs:
            if i in used_p or tid in used_t:
                continue
            used_p.add(i)
            used_t.add(tid)
            tr = self.tracks[tid]
            prev, prev_t = tr.last, tr.last_t
            tr.last, tr.last_t = people[i], t
            out.append((tr, prev, t - prev_t))
        for i, p in enumerate(people):
            if i not in used_p:
                tr = Track(tid=self._next, last=p, last_t=t)
                self._next += 1
                self.tracks[tr.tid] = tr
                out.append((tr, None, 0.0))

        for tr, _, _ in out:
            p = tr.last
            tr.history.append((t, p.facing_front, p.head_up, p.upright))
            while tr.history and t - tr.history[0][0] > self.window:
                tr.history.popleft()
        return out

    @staticmethod
    def smoothed(tr: Track, idx: int) -> Optional[bool]:
        """Majority vote over the smoothing window (idx 1=facing, 2=head_up, 3=upright)."""
        vals = [h[idx] for h in tr.history if h[idx] is not None]
        if not vals:
            return None
        return sum(vals) / len(vals) >= 0.5

    def head_changed(self, tr: Track, t: float, hold_s: float = 1.5) -> bool:
        """True when the person's head direction (up/down) has clearly flipped."""
        tr.head_hist.append((t, tr.last.head_up))
        while tr.head_hist and t - tr.head_hist[0][0] > hold_s:
            tr.head_hist.popleft()
        vals = [v for _, v in tr.head_hist if v is not None]
        if len(vals) < 2:
            return False
        state = sum(vals) / len(vals) >= 0.5
        changed = tr.stable_head is not None and state != tr.stable_head
        tr.stable_head = state
        return changed

    def hand_raise_event(self, tr: Track, t: float) -> bool:
        """Count a hand raise once it has lasted hand_raise_seconds."""
        if tr.last.hand_raised:
            tr.lowered_since = None
            if tr.raise_since is None:
                tr.raise_since = t
            if not tr.raise_counted and t - tr.raise_since >= self.raise_s:
                tr.raise_counted = True
                return True
        else:
            if tr.lowered_since is None:
                tr.lowered_since = t
            if t - tr.lowered_since >= 1.0:   # re-arm after the hand is down for 1 s
                tr.raise_since, tr.raise_counted = None, False
        return False

    def reset(self) -> None:
        self.tracks.clear()
