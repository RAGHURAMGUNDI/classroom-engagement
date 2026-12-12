"""Aggregate classroom acoustic activity from per-frame VAD results (no audio content).

Inputs per 32 ms frame and approved channel: speech probability p and level L (dBFS).
Channels: "instructor" (lapel microphone) and/or "classroom" (room microphone).

Definitions (frame f; thresholds from config `audio`):

  instructor speech   I_f = 1[p_inst,f >= theta]                         (median-smoothed)
  room speech         R_f = 1[p_room,f >= theta]
  leakage attenuation A   = median(L_inst - L_room over frames with I_f=1 and p_room high)
                            (how much quieter the instructor's voice is on the room mic)
  class speech        C_f = R_f * 1[ not I_f  or  L_room,f - (L_inst,f - A) >= m_leak ]
                            (room speech that is not just the instructor leaking in)
  states              S (silence) / I only / C only / O (overlap, both)
  noise floor         N_t = 10th percentile of L_room over the last 60 s
  relative activity   L_room,f - N_t   (dB above the room's own background)

Per minute:
  speech_pct = 100 * mean(I or C); silence_pct = 100 - speech_pct;
  instructor_pct, class_pct, overlap_pct = 100 * mean(state);
  speech_silence_ratio = speech frames / silence frames;
  turns = number of changes of dominant party (I <-> C) after bridging silent gaps
          shorter than gap_s and ignoring runs shorter than min_turn_s;
  turn_mean_s (instructor), class_turn_mean_s;
  rel_activity_db = median relative room activity;
  snr_db = max over channels of (mean L over that channel's speech frames - its 10th
  percentile L) (signal quality for weighting); clipping_pct = 100 * mean(L > -1 dBFS).

Turn-taking here is between the instructor channel and "everyone else in the room";
individual students are never distinguished.
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional

import numpy as np

from .vad import FRAME_S


def _median_smooth(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1 or len(x) < k:
        return x
    pad = k // 2
    xp = np.pad(x, pad, mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


class AudioActivity:
    def __init__(self, cfg: Dict):
        a = cfg.get("audio", {})
        self.theta = a.get("speech_threshold", 0.5)
        self.m_leak = a.get("leak_margin_db", 6.0)
        self.gap_s = a.get("turn_gap_s", 1.5)
        self.min_turn_s = a.get("min_turn_s", 1.0)
        self.smooth_k = a.get("smooth_frames", 5)
        self.floor_hist = deque(maxlen=int(60 / FRAME_S))
        self.atten_hist = deque(maxlen=int(120 / FRAME_S))
        self.reset()

    def reset(self):
        self.buf: Dict[str, List] = {"t": [], "inst_p": [], "inst_l": [], "room_p": [], "room_l": []}

    def add(self, t: float, inst: Optional[tuple], room: Optional[tuple]) -> None:
        """One 32 ms frame in VIDEO time. inst/room = (p, level_db) or None if absent."""
        b = self.buf
        b["t"].append(t)
        b["inst_p"].append(np.nan if inst is None else inst[0])
        b["inst_l"].append(np.nan if inst is None else inst[1])
        b["room_p"].append(np.nan if room is None else room[0])
        b["room_l"].append(np.nan if room is None else room[1])

    def states(self):
        """Per-frame state arrays for the buffered frames: I, C (booleans), rel activity."""
        b = {k: np.asarray(v, float) for k, v in self.buf.items()}
        has_i = ~np.isnan(b["inst_p"]).all()
        has_r = ~np.isnan(b["room_p"]).all()
        I = _median_smooth((np.nan_to_num(b["inst_p"]) >= self.theta).astype(float), self.smooth_k) > 0.5 \
            if has_i else np.zeros(len(b["t"]), bool)
        R = _median_smooth((np.nan_to_num(b["room_p"]) >= self.theta).astype(float), self.smooth_k) > 0.5 \
            if has_r else np.zeros(len(b["t"]), bool)
        if has_i and has_r:
            sel = I & (np.nan_to_num(b["room_p"]) >= self.theta)
            for d in (b["inst_l"] - b["room_l"])[sel]:
                if np.isfinite(d):
                    self.atten_hist.append(float(d))
            A = float(np.median(self.atten_hist)) if self.atten_hist else 20.0
            excess = b["room_l"] - (b["inst_l"] - A)
            C = R & (~I | (np.nan_to_num(excess, nan=-99) >= self.m_leak))
        else:
            C = R
        rel = np.full(len(b["t"]), np.nan)
        if has_r:
            for i, l in enumerate(b["room_l"]):
                if np.isfinite(l):
                    self.floor_hist.append(l)
                    rel[i] = l - float(np.percentile(self.floor_hist, 10))
        return I, C, rel, b

    def flush(self) -> Dict[str, Optional[float]]:
        n = len(self.buf["t"])
        out = {"audio_available": 0}
        if n == 0:
            self.reset()
            return out
        I, C, rel, b = self.states()
        has_i = ~np.isnan(b["inst_p"]).all()
        has_r = ~np.isnan(b["room_p"]).all()
        speech = I | C
        O = I & C
        out.update({
            "audio_available": 1,
            "audio_channels": ("I" if has_i else "") + ("C" if has_r else ""),
            "audio_speech_pct": round(100 * float(speech.mean()), 1),
            "audio_silence_pct": round(100 * float((~speech).mean()), 1),
            "audio_instructor_pct": round(100 * float(I.mean()), 1) if has_i else None,
            "audio_class_pct": round(100 * float((C & ~I).mean() + O.mean()), 1) if has_r else None,
            "audio_overlap_pct": round(100 * float(O.mean()), 1) if (has_i and has_r) else None,
            "audio_speech_silence_ratio": round(float(speech.sum()) / max(float((~speech).sum()), 1.0), 3),
        })
        turns, t_i, t_c = turn_taking(I, C, FRAME_S, self.gap_s, self.min_turn_s)
        if has_i and has_r:
            out["audio_turns"] = turns
            out["audio_turn_mean_s"] = round(float(np.mean(t_i)), 1) if t_i else None
            out["audio_class_turn_mean_s"] = round(float(np.mean(t_c)), 1) if t_c else None
        if has_r:
            fr = rel[np.isfinite(rel)]
            out["audio_rel_activity_db"] = round(float(np.median(fr)), 1) if len(fr) else None
        # Signal quality: per channel, mean level of its own speech frames minus its 10th-percentile
        # level (noise floor); the best channel decides. (A room mic during a lecture mostly hears
        # the instructor faintly, so it must not make the whole audio look unreliable.)
        snrs = []
        for p_key, l_key, mask in (("inst_p", "inst_l", I), ("room_p", "room_l", C | I)):
            lv = b[l_key]
            ok = np.isfinite(lv)
            if ok.sum() >= 20 and (mask & ok).sum() >= 5:
                snrs.append(float(np.mean(lv[mask & ok])) - float(np.percentile(lv[ok], 10)))
        out["audio_snr_db"] = round(max(snrs), 1) if snrs else None
        levels = np.concatenate([b["inst_l"][np.isfinite(b["inst_l"])], b["room_l"][np.isfinite(b["room_l"])]])
        out["audio_clipping_pct"] = round(100 * float(np.mean(levels > -1.0)), 2) if len(levels) else None
        self.reset()
        return out


def turn_taking(I: np.ndarray, C: np.ndarray, dt: float, gap_s: float, min_turn_s: float):
    """Count changes of the dominant party (instructor vs class) and turn durations.

    Frames with only I -> 'I', only C -> 'C'; overlap and silence -> no party. Silent or
    overlapping gaps shorter than gap_s inside one party's speech are bridged; runs
    shorter than min_turn_s are ignored. Returns (n_changes, instructor turn lengths,
    class turn lengths) in seconds.
    """
    lab = np.where(I & ~C, 1, np.where(C & ~I, 2, 0))
    runs = []  # (label, start, length)
    i = 0
    while i < len(lab):
        j = i
        while j < len(lab) and lab[j] == lab[i]:
            j += 1
        runs.append([int(lab[i]), i, j - i])
        i = j
    merged = []
    max_gap = int(round(gap_s / dt))
    for r in runs:
        if r[0] == 0:
            merged.append(r)
            continue
        # bridge: party, short gap, same party
        if len(merged) >= 2 and merged[-1][0] == 0 and merged[-1][2] <= max_gap and merged[-2][0] == r[0]:
            gap = merged.pop()
            merged[-1][2] += gap[2] + r[2]
        elif merged and merged[-1][0] == r[0]:
            merged[-1][2] += r[2]
        else:
            merged.append(r)
    min_len = int(round(min_turn_s / dt))
    turns = [(lbl, n * dt) for lbl, _, n in merged if lbl and n >= min_len]
    changes = sum(1 for a, b in zip(turns, turns[1:]) if a[0] != b[0])
    return changes, [d for l, d in turns if l == 1], [d for l, d in turns if l == 2]
