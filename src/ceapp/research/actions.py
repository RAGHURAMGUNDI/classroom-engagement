"""F5: temporal skeleton action recognition.

Single frames confuse actions that look alike (a stretch vs a raised hand, a
brief glance vs turning to talk). This module looks at a short window
(default 3 s) of each tracked person's normalised skeleton and recognises:

- hand_raise   one wrist above the head, held >= hand_raise_seconds, the other arm not up
- stretch      both wrists above the head at the same time (not counted as a hand raise)
- stand_up     shoulders rise by > stand_rise shoulder-widths and stay up
- writing      head down, a wrist low near the desk, small steady wrist motion
- turn_to_peer head turned sideways (not down) for >= turn_seconds

The rules are transparent and their thresholds are in config.yaml. A trained
skeleton model (e.g. an ST-GCN exported to ONNX) can be plugged in later via
`SkeletonModel`; it must output the same labels.

Only onset counts per minute are stored (class level). Per-person windows are
in memory only.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..features import L_SH, L_WR, NOSE, R_SH, R_WR, PersonFeatures

ACTIONS = ("hand_raise", "stretch", "stand_up", "writing", "turn_to_peer")


def normalise(p: PersonFeatures) -> np.ndarray:
    """Keypoints relative to the shoulder midpoint, in shoulder-widths (y grows downwards)."""
    return (p.keypoints - p.center) / max(p.shoulder_width, 1e-6)


def _wrist_up(p: PersonFeatures, wr: int) -> Optional[bool]:
    if not (p.visible[wr] and p.visible[NOSE]):
        return None
    return bool(p.keypoints[wr][1] < p.keypoints[NOSE][1])


def classify_window(window: Sequence[Tuple[float, PersonFeatures]], cfg: Dict) -> Dict[str, bool]:
    """Return which actions are active at the END of this window."""
    a = cfg.get("actions", {})
    hand_s = cfg["features"]["hand_raise_seconds"]
    res = {k: False for k in ACTIONS}
    window = list(window)
    if window:
        # Pixel positions from different cameras cannot be compared (multi-camera fusion
        # may pick another view of the same person), so use only the latest camera's frames.
        cam = window[-1][1].cam
        window = [w for w in window if w[1].cam == cam]
    if len(window) < 2:
        return res
    times = np.array([t for t, _ in window])
    people = [p for _, p in window]
    t_end = times[-1]

    # Arms: how long each wrist has been up, counted back from the end of the window.
    def held(wr: int) -> float:
        start = None
        for t, p in reversed(window):
            if _wrist_up(p, wr):
                start = t
            else:
                break
        return 0.0 if start is None else float(t_end - start)

    l_up, r_up = _wrist_up(people[-1], L_WR), _wrist_up(people[-1], R_WR)
    l_held, r_held = held(L_WR), held(R_WR)
    both_up = bool(l_up) and bool(r_up)
    if both_up:
        res["stretch"] = True
    elif (l_up and l_held >= hand_s) or (r_up and r_held >= hand_s):
        res["hand_raise"] = True

    # Standing up: shoulders (image y) rose a lot relative to the start of the window.
    ys = np.array([p.center[1] for p in people])
    sw = float(np.median([p.shoulder_width for p in people]))
    k = max(1, len(ys) // 3)
    rise = (np.median(ys[:k]) - np.median(ys[-k:])) / max(sw, 1e-6)
    if rise >= a.get("stand_rise", 0.8):
        res["stand_up"] = True

    # Writing: head down most of the window, a wrist low, wrist moving a little.
    downs = [p.head_up is False for p in people if p.head_up is not None]
    if len(downs) >= 2 and np.mean(downs) >= 0.7:
        per_wrist = {L_WR: [], R_WR: []}
        for (t0, p0), (t1, p1) in zip(window[:-1], window[1:]):
            dt = t1 - t0
            for wr in (L_WR, R_WR):
                if dt > 0 and p0.visible[wr] and p1.visible[wr] and p0.cam == p1.cam:
                    rel0, rel1 = normalise(p0)[wr], normalise(p1)[wr]
                    per_wrist[wr].append(np.linalg.norm(rel1 - rel0) / dt)
        # The writing hand is the more active one; the other often rests.
        speeds = [float(np.median(v)) for v in per_wrist.values() if v]
        low = any(p.visible[wr] and normalise(p)[wr][1] > 0.3 for p in people[-2:] for wr in (L_WR, R_WR))
        if speeds and low:
            s = max(speeds)
            if a.get("writing_motion_min", 0.03) <= s <= a.get("writing_motion_max", 0.8):
                res["writing"] = True

    # Turning to a peer: sideways head, not looking down, sustained.
    turn_s = a.get("turn_seconds", 2.0)
    yaw_thr = a.get("turn_yaw", 0.3)
    start = None
    for t, p in reversed(window):
        if p.yaw is not None and abs(p.yaw) >= yaw_thr and p.head_up is not False:
            start = t
        else:
            break
    if start is not None and t_end - start >= turn_s:
        res["turn_to_peer"] = True
    return res


class ActionCounter:
    """Turns per-track active actions into onset counts per minute (class level)."""

    def __init__(self, cfg: Dict, model: "Optional[SkeletonModel]" = None):
        self.cfg = cfg
        self.model = model
        self.reset()

    def reset(self):
        self.onsets = {k: 0 for k in ACTIONS}
        self.writing_frames = 0
        self.person_frames = 0

    def update(self, track, t: float, count: bool = True) -> Dict[str, bool]:
        """Returns onsets for this track at time t (True only on the first frame of an action).

        count=False keeps the track's state up to date without counting (used for
        people seen only by a side camera, whose position estimate is less stable).
        """
        active = self.model.classify(track.window) if self.model else classify_window(track.window, self.cfg)
        refractory = self.cfg.get("actions", {}).get("refractory_s", 5.0)
        onsets = {}
        for k in ACTIONS:
            was = track.action_state.get(k, False)
            # Count a new start only if the same action did not start in the last few
            # seconds (a camera switch or one noisy frame must not count it twice).
            recent = t - track.action_since.get(k, -1e9) < refractory
            onsets[k] = active[k] and not was and not recent and count
            if onsets[k]:
                self.onsets[k] += 1
                track.action_since[k] = t
            track.action_state[k] = active[k]
        self.person_frames += 1
        self.writing_frames += int(active["writing"])
        return onsets

    def flush(self) -> Dict[str, Optional[float]]:
        out = {f"act_{k}": v for k, v in self.onsets.items()}
        out["writing_pct"] = round(100 * self.writing_frames / self.person_frames, 1) if self.person_frames else None
        self.reset()
        return out


class SkeletonModel:
    """Placeholder interface for a trained temporal skeleton model in ONNX.

    Input: (1, T, 17, 3) normalised keypoints + confidence. Output: scores for ACTIONS.
    Not used unless actions.model_onnx is set in config.yaml.
    """

    def __init__(self, path: str, frames: int = 16, threshold: float = 0.5):
        import onnxruntime as ort
        self.sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.frames, self.threshold = frames, threshold

    def classify(self, window) -> Dict[str, bool]:
        seq = [np.concatenate([normalise(p), p.scores[:, None] if p.scores is not None else np.ones((17, 1))], 1)
               for _, p in window][-self.frames:]
        while len(seq) < self.frames:
            seq.insert(0, seq[0])
        x = np.asarray(seq, np.float32)[None]
        scores = self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0][0]
        return {k: bool(s >= self.threshold) for k, s in zip(ACTIONS, scores)}
