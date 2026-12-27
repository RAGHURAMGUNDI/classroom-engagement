"""Turn per-frame observations into per-minute, class-level numbers.

Only these aggregates leave memory. Per-person values are summed into
counters and then thrown away.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

from .research.uncertainty import ShareWithUncertainty, z_for

ZONES = ("front", "middle", "back")
PROB_KEYS = {"facing_front": "p_facing", "head_up": "p_head_up", "looking_down": "p_looking_down"}


def zone_of(y_norm: float, cfg: Dict, room=None) -> str:
    """Front/middle/back by distance from the board (if calibrated) or image height."""
    r = cfg.get("room", {})
    if room is not None and r.get("front_until_m") is not None:
        d = float(room[1])
        return "front" if d < r["front_until_m"] else ("middle" if d < r["middle_until_m"] else "back")
    z = cfg["zones"]
    if y_norm < z["back_until"]:
        return "back"
    if y_norm < z["middle_until"]:
        return "middle"
    return "front"


class _ZoneShares:
    """Per-indicator, contributor-aware shares for one group (class or zone).

    Review R1-01 / R1-07. For each indicator j and frame f, n_jf = number of students
    (not accessibility-excluded) with a VALID measurement of j in that frame. A frame
    counts for j only if n_jf >= k. The minute value is the person-observation-weighted
    ratio over those frames,

        share_j = sum_f sum_i p_ijf / sum_f n_jf          (same estimand as the class interval),

    and it is published only if at least `min_valid_share` of the minute's frames were
    valid for j. So no published number is ever computed from fewer than k measured
    students, whatever the number of visible people.
    """

    def __init__(self, k: int = 5, min_valid_share: float = 0.5):
        self.k, self.min_valid_share = k, min_valid_share
        self.sum = defaultdict(float)       # sum of probabilities / values over valid frames
        self.cnt = defaultdict(int)         # person-observations over valid frames
        self.vframes = defaultdict(int)     # valid frames per indicator
        self.frames = 0
        self.people = []
        self.posture_people = []
        self.hands = 0
        self.hand_frames = 0

    def _add(self, key: str, vals: List[float]):
        if len(vals) >= self.k:
            self.sum[key] += float(np.sum(vals))
            self.cnt[key] += len(vals)
            self.vframes[key] += 1

    def add_frame(self, states: List[Dict]):
        self.frames += 1
        self.people.append(len(states))
        posture = [s for s in states if not s.get("excluded")]
        self.posture_people.append(len(posture))
        for key, pk in PROB_KEYS.items():
            self._add(key, [s[pk] for s in posture if s.get(pk) is not None])
        self._add("upright", [float(s["upright"]) for s in posture if s.get("upright") is not None])
        self._add("movement", [s["movement"] for s in posture if s.get("movement") is not None])
        # Accessibility-excluded people count only towards presence, never behaviour.
        armed = [s for s in posture if s.get("hand_onset") is not None]
        if len(armed) >= self.k:
            self.hands += sum(int(s["hand_onset"]) for s in armed)
            self.hand_frames += 1

    def indicator_n(self, key: str) -> Optional[float]:
        """Mean number of measured contributors per valid frame (None if not published)."""
        if not self.frames or self.vframes[key] < self.min_valid_share * self.frames:
            return None
        return self.cnt[key] / self.vframes[key]

    def result(self, min_group: int) -> Dict:
        pm = float(np.mean(self.people)) if self.people else 0.0
        ppm = float(np.mean(self.posture_people)) if self.posture_people else 0.0
        ok = ppm >= min_group
        out = {"people_mean": round(pm, 2), "insufficient": int(not ok), "behaviour_people": round(ppm, 2)}
        ns = []
        for key in ("facing_front", "head_up", "looking_down", "upright"):
            n = self.indicator_n(key)
            out[f"{key}_pct"] = round(100 * self.sum[key] / self.cnt[key], 1) if ok and n is not None else None
            if out[f"{key}_pct"] is not None:
                ns.append(n)
        n = self.indicator_n("movement")
        out["movement"] = round(self.sum["movement"] / self.cnt["movement"], 4) if ok and n is not None else None
        if out["movement"] is not None:
            ns.append(n)
        out["hand_raises"] = self.hands if ok and self.hand_frames >= self.min_valid_share * self.frames else None
        out["min_indicator_n"] = round(min(ns), 1) if ns else None
        return out


class MinuteAggregator:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.min_group = cfg["privacy"]["min_group_size"]
        self.expected = cfg["privacy"].get("expected_students")
        self.bin_s = cfg["features"]["sync_bin_s"]
        self.sync_share = cfg["features"]["sync_event_share"]
        u = cfg.get("uncertainty", {})
        self.max_ci = u.get("max_ci_width", 40)
        self.z = z_for(u.get("confidence_level", 0.95))
        self.reset()

    def reset(self):
        vs = self.cfg["privacy"].get("min_valid_frame_share", 0.5)
        self.cls = _ZoneShares(self.min_group, vs)
        self.zones = {z: _ZoneShares(self.min_group, vs) for z in ZONES}
        self.prob = {k: ShareWithUncertainty() for k in PROB_KEYS}
        self.conf, self.missing, self.latency = [], [], []
        self.upright_measurable = self.upright_total = 0
        self.excluded = self.person_frames = 0
        self.frames = 0
        self.sync_bins = defaultdict(lambda: {"changed": set(), "visible": []})

    def add_frame(self, t: float, states: List[Dict], latency_ms: float):
        """states: one dict per visible tracked student (in memory only)."""
        self.frames += 1
        self.latency.append(latency_ms)
        self.cls.add_frame(states)
        for z in ZONES:
            self.zones[z].add_frame([s for s in states if s["zone"] == z])
        posture = [s for s in states if not s.get("excluded")]
        for key, pk in PROB_KEYS.items():
            self.prob[key].max_people = max(self.prob[key].max_people, len(posture))
            vals = [(s.get(pk), s.get("tid")) for s in posture if s.get(pk) is not None]
            # interval uses exactly the frames the point estimate uses (>= k measured students)
            if len(vals) >= self.min_group:
                self.prob[key].add_frame([v for v, _ in vals], [i for _, i in vals])
            else:
                self.prob[key].unknown += len(posture) - len(vals)
                self.prob[key].total += len(posture)
        for s in states:
            self.person_frames += 1
            self.excluded += int(bool(s.get("excluded")))
            self.conf.append(s["conf"])
            self.missing.append(s["missing"])
            if not s.get("excluded"):
                self.upright_total += 1
                self.upright_measurable += s.get("upright") is not None
        b = self.sync_bins[int(t // self.bin_s)]
        b["visible"].append(len(states))
        for s in states:
            if s.get("head_changed"):
                b["changed"].add(s["tid"])

    def flush(self) -> Dict:
        res = self.cls.result(self.min_group)
        ok = not res["insufficient"]
        unknown = []
        for key in PROB_KEYS:
            r = self.prob[key].result(self.min_group, self.max_ci, self.z)
            if r["unknown_pct"] is not None:
                unknown.append(r["unknown_pct"])
            if ok and res.get(f"{key}_pct") is not None:
                # point estimate and interval: same estimand (ratio over valid frames)
                res[f"{key}_pct"] = r["pct"]
                res[f"{key}_ci_low"], res[f"{key}_ci_high"] = r["ci_low"], r["ci_high"]
                if key == "head_up":
                    res["ci_method"] = r["ci_method"]
                    res["id_fragmentation"] = r.get("fragmentation")
            res.setdefault("uncertain", 0)
            res["uncertain"] = int(res["uncertain"] or (r["uncertain"] if ok else 0))
        shares = []
        for b in self.sync_bins.values():
            vis = np.mean(b["visible"]) if b["visible"] else 0
            if vis >= self.min_group:
                shares.append(len(b["changed"]) / vis)
        res.update({
            "n_frames": self.frames,
            "people_max": int(max(self.cls.people)) if self.cls.people else 0,
            "coverage_pct": round(100 * res["people_mean"] / self.expected, 1) if self.expected else None,
            "kpt_conf_mean": round(float(np.mean(self.conf)), 3) if self.conf else None,
            "missing_kpt_pct": round(100 * float(np.mean(self.missing)), 1) if self.missing else None,
            "upright_measurable_pct": round(100 * self.upright_measurable / self.upright_total, 1) if self.upright_total else None,
            "unknown_pct": round(float(np.mean(unknown)), 1) if unknown else None,
            "excluded_pct": round(100 * self.excluded / self.person_frames, 1) if self.person_frames else None,
            "_excluded_people": self.excluded / self.frames if self.frames else 0.0,
            "latency_ms_mean": round(float(np.mean(self.latency)), 1) if self.latency else None,
            "latency_ms_p95": round(float(np.percentile(self.latency, 95)), 1) if self.latency else None,
            "sync_peak": round(min(max(shares), 1.0), 3) if ok and shares else None,
            "sync_events": sum(1 for s in shares if s >= self.sync_share) if ok else None,
        })
        zones = {z: self.zones[z].result(self.min_group) for z in ZONES}
        self.reset()
        return {"class": res, "zones": zones}
