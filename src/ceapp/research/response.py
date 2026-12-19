"""F4: teacher-student response mapping.

Question answered: when the teacher does X, how does the class's observable
behaviour change in the following seconds?

Teacher events come from:
- the teacher's own skeleton, if a camera sees them (config teacher.region:
  the area of a camera image where the teacher stands). Detected events:
  gesture (a wrist above the shoulder for >= gesture_seconds), walk_start
  (moving faster than walk_speed for >= 1 s after standing still);
- an event log the instructor/software provides (CSV time_s,event), e.g.
  slide_change, question, demo.

For each event type the class-level series (head up, facing front, looking
down, movement) is averaged before and after the event (event-locked
averaging). The result is compared with the same calculation at random
times (permutation test), so a "response" is only reported when it is
larger than what random moments would give. Only these summaries are stored.

The teacher is treated by role and position only; no identity.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..features import L_SH, L_WR, R_SH, R_WR, PersonFeatures

INDICATORS = ("head_up", "facing_front", "looking_down", "movement")


def load_events(path: Path) -> List[Tuple[float, str]]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out.append((float(r["time_s"]), r["event"].strip()))
    return sorted(out)


class TeacherEventDetector:
    def __init__(self, cfg: Dict):
        t = cfg.get("teacher", {})
        self.gesture_s = t.get("gesture_seconds", 0.5)
        self.walk_speed = t.get("walk_speed", 0.6)  # shoulder-widths per second
        self.thr = cfg["features"]["keypoint_conf"]
        self.gesture_since: Optional[float] = None
        self.gesture_on = False
        self.fast_since: Optional[float] = None
        self.walking = False
        self.prev: Optional[Tuple[float, np.ndarray, float]] = None
        self.present = self.moving = self.frames = 0

    def update(self, t: float, teacher: Optional[PersonFeatures]) -> List[str]:
        self.frames += 1
        events: List[str] = []
        if teacher is None:
            self.prev, self.gesture_since, self.fast_since = None, None, None
            return events
        self.present += 1
        kp, vis = teacher.keypoints, teacher.visible
        up = any(vis[w] and vis[s] and kp[w][1] < kp[s][1] for w, s in ((L_WR, L_SH), (R_WR, R_SH)))
        if up:
            self.gesture_since = t if self.gesture_since is None else self.gesture_since
            if not self.gesture_on and t - self.gesture_since >= self.gesture_s:
                self.gesture_on = True
                events.append("teacher_gesture")
        else:
            self.gesture_since, self.gesture_on = None, False
        if self.prev is not None:
            pt, pc, psw = self.prev
            dt = t - pt
            speed = np.linalg.norm(teacher.center - pc) / max(psw, 1.0) / dt if dt > 0 else 0.0
            if speed >= self.walk_speed:
                self.moving += 1
                self.fast_since = t if self.fast_since is None else self.fast_since
                if not self.walking and t - self.fast_since >= 1.0:
                    self.walking = True
                    events.append("teacher_walk_start")
            else:
                self.fast_since, self.walking = None, False
        self.prev = (t, teacher.center.copy(), teacher.shoulder_width)
        return events

    def minute_stats(self) -> Dict[str, Optional[float]]:
        out = {"teacher_present_pct": round(100 * self.present / self.frames, 1) if self.frames else None,
               "teacher_moving_pct": round(100 * self.moving / self.present, 1) if self.present else None}
        self.present = self.moving = self.frames = 0
        return out


def pick_teacher(people: List[PersonFeatures], region: Optional[Sequence[float]], cam: int) -> Optional[PersonFeatures]:
    """The largest person whose centre lies in the teacher region of the given camera."""
    if not region:
        return None
    cands = [p for p in people if p.cam == cam and region[0] <= p.x_norm <= region[2]
             and region[1] <= p.y_norm <= region[3]]
    return max(cands, key=lambda p: p.shoulder_width) if cands else None


def event_locked_delta(times: np.ndarray, values: np.ndarray, event_t: float, pre_s: float,
                       post_s: float, lag_s: float) -> Optional[float]:
    pre = values[(times >= event_t - pre_s) & (times < event_t)]
    post = values[(times >= event_t + lag_s) & (times <= event_t + post_s)]
    pre, post = pre[~np.isnan(pre)], post[~np.isnan(post)]
    if len(pre) < 2 or len(post) < 2:
        return None
    return float(post.mean() - pre.mean())


def peak_latency(times: np.ndarray, values: np.ndarray, event_t: float, pre_s: float, post_s: float) -> Optional[float]:
    base = values[(times >= event_t - pre_s) & (times < event_t)]
    sel = (times >= event_t) & (times <= event_t + post_s)
    if len(base) < 2 or sel.sum() < 2:
        return None
    dev = np.abs(values[sel] - np.nanmean(base))
    if np.all(np.isnan(dev)):
        return None
    return float(times[sel][int(np.nanargmax(dev))] - event_t)


class ResponseMapper:
    """Keeps the class-level series for the session (aggregates only) and maps events to responses."""

    def __init__(self, cfg: Dict, seed: int = 0):
        r = cfg.get("response", {})
        self.pre, self.post, self.lag = r.get("pre_s", 10), r.get("post_s", 20), r.get("lag_s", 2)
        self.n_null = r.get("n_null", 200)
        self.min_events = r.get("min_events", 8)
        self.rng = np.random.default_rng(seed)
        self.t: List[float] = []
        self.series: Dict[str, List[float]] = {k: [] for k in INDICATORS}
        self.events: List[Tuple[float, str]] = []

    def add_frame(self, t: float, class_values: Dict[str, Optional[float]]):
        self.t.append(t)
        for k in INDICATORS:
            v = class_values.get(k)
            self.series[k].append(np.nan if v is None else float(v))

    def mask(self, hide) -> None:
        """Blank the class series at times where hide(t) is true (suppressed minutes)."""
        for k in self.series:
            self.series[k] = [np.nan if hide(t) else v for t, v in zip(self.t, self.series[k])]

    def add_event(self, t: float, kind: str):
        self.events.append((t, kind))

    def summarise(self) -> List[Dict]:
        if len(self.t) < 10 or not self.events:
            return []
        times = np.asarray(self.t)
        out = []
        for kind in sorted({k for _, k in self.events}):
            ev = [t for t, k in self.events if k == kind]
            for ind in INDICATORS:
                vals = np.asarray(self.series[ind])
                deltas = [d for d in (event_locked_delta(times, vals, e, self.pre, self.post, self.lag) for e in ev)
                          if d is not None]
                if len(deltas) < self.min_events:
                    continue
                mean_d = float(np.mean(deltas))
                boots = [np.mean(self.rng.choice(deltas, len(deltas))) for _ in range(500)]
                lo, hi = np.percentile(boots, [2.5, 97.5])
                # Null: the same event pattern circularly shifted by a random offset.
                # This keeps the spacing of events and the autocorrelation of the
                # series (independent uniform times would ignore both).
                lo_t, hi_t = times[0] + self.pre, times[-1] - self.post
                null = []
                if hi_t > lo_t:
                    span = hi_t - lo_t
                    evs = np.asarray(ev, float)
                    for _ in range(self.n_null):
                        off = self.rng.uniform(self.pre + self.post, max(span - self.pre - self.post, self.pre + self.post + 1))
                        rt = lo_t + np.mod(evs - lo_t + off, span)
                        nd = [d for d in (event_locked_delta(times, vals, x, self.pre, self.post, self.lag)
                                          for x in rt) if d is not None]
                        if nd:
                            null.append(np.mean(nd))
                p = (1 + sum(abs(n) >= abs(mean_d) for n in null)) / (1 + len(null)) if null else None
                lats = [x for x in (peak_latency(times, vals, e, self.pre, self.post) for e in ev) if x is not None]
                scale = 1.0 if ind == "movement" else 100.0
                out.append({"event_type": kind, "indicator": ind, "n_events": len(deltas),
                            "delta": round(mean_d * scale, 3), "ci_low": round(lo * scale, 3),
                            "ci_high": round(hi * scale, 3), "p_value": None if p is None else round(p, 4),
                            "peak_latency_s": round(float(np.median(lats)), 1) if lats else None})
        return out
