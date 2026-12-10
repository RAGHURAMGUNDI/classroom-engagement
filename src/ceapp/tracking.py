"""Short-lived anonymous tracking.

Why: to smooth posture over a few seconds, recognise short actions and count a
hand raise once, we need to know that a body in this frame is the same body as
a moment ago.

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
    window: Deque[Tuple[float, PersonFeatures]] = field(default_factory=deque)  # for action recognition
    stable_head: Optional[bool] = None
    pitch_obs: List[float] = field(default_factory=list)  # personal reference (accessibility)
    action_state: Dict[str, bool] = field(default_factory=dict)
    action_since: Dict[str, float] = field(default_factory=dict)


class Tracker:
    def __init__(self, cfg: Dict):
        f = cfg["features"]
        self.timeout = f["track_timeout_s"]
        self.max_jump = f["track_max_jump"]
        self.window = f["smoothing_window_s"]
        self.action_window = cfg.get("actions", {}).get("window_s", 3.0)
        # Vertical moves count less: standing up moves the shoulders up ~1.6
        # shoulder-widths, and in room coordinates it shifts the estimated depth.
        self.vertical_weight = f.get("track_vertical_weight", 0.4)
        # Apparent body size must stay similar: someone standing up should not be
        # matched to the (smaller-looking) person sitting behind them.
        self.size_weight = f.get("track_size_weight", 6.0)
        self.tracks: Dict[int, Track] = {}
        self._next = 0

    def update(self, people: List[PersonFeatures], t: float):
        """Match people to tracks. Returns a list of (track, previous features, dt)."""
        for tid in [k for k, tr in self.tracks.items() if t - tr.last_t > self.timeout]:
            del self.tracks[tid]

        pairs = []
        for i, p in enumerate(people):
            for tid, tr in self.tracks.items():
                if p.cam == tr.last.cam:
                    # Same camera: image positions are the most stable (standing up shifts
                    # the estimated floor position in room coordinates).
                    diff, scale = p.center - tr.last.center, p.shoulder_width
                elif p.room is not None and tr.last.room is not None:
                    diff, scale = p.room - tr.last.room, p.track_scale  # different camera: room coordinates
                else:
                    continue
                d = float(np.hypot(diff[0], diff[1] * self.vertical_weight)) / max(scale, 1e-6)
                if p.cam == tr.last.cam:
                    size_change = abs(np.log(max(p.shoulder_width, 1e-6) / max(tr.last.shoulder_width, 1e-6)))
                    d += self.size_weight * max(0.0, size_change - 0.12)  # ignore normal jitter (~10%)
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
            tr.window.append((t, p))
            while tr.window and t - tr.window[0][0] > self.action_window:
                tr.window.popleft()
            if p.pitch is not None and len(tr.pitch_obs) < 2000:
                tr.pitch_obs.append(p.pitch)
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

    def reset(self) -> None:
        self.tracks.clear()
