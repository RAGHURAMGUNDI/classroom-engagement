"""Turn per-frame observations into per-minute, class-level numbers.

Only these aggregates leave memory. Per-person values are summed into
counters and then thrown away.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional

import numpy as np

ZONES = ("front", "middle", "back")
SHARE_KEYS = ("facing_front", "head_up", "looking_down", "upright")


def zone_of(y_norm: float, cfg: Dict) -> str:
    z = cfg["zones"]
    if y_norm < z["back_until"]:
        return "back"
    if y_norm < z["middle_until"]:
        return "middle"
    return "front"


class _Shares:
    """Running sums for share-of-people indicators."""

    def __init__(self):
        self.yes = defaultdict(float)
        self.n = defaultdict(float)
        self.people = []
        self.hand_raises = 0
        self.move_sum, self.move_n = 0.0, 0

    def add_frame(self, states: List[Dict], hand_raises: int, moves: List[float]):
        self.people.append(len(states))
        for k in SHARE_KEYS:
            vals = [s[k] for s in states if s[k] is not None]
            if vals:
                self.yes[k] += sum(vals) / len(vals)
                self.n[k] += 1
        self.hand_raises += hand_raises
        self.move_sum += sum(moves)
        self.move_n += len(moves)

    def result(self, min_group: int) -> Dict[str, Optional[float]]:
        people_mean = float(np.mean(self.people)) if self.people else 0.0
        ok = people_mean >= min_group
        out = {"people_mean": round(people_mean, 2), "insufficient": int(not ok)}
        for k in SHARE_KEYS:
            out[f"{k}_pct"] = round(100 * self.yes[k] / self.n[k], 1) if ok and self.n[k] else None
        out["hand_raises"] = self.hand_raises if ok else None
        out["movement"] = round(self.move_sum / self.move_n, 4) if ok and self.move_n else None
        return out


class MinuteAggregator:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.min_group = cfg["privacy"]["min_group_size"]
        self.expected = cfg["privacy"].get("expected_students")
        self.bin_s = cfg["features"]["sync_bin_s"]
        self.sync_share = cfg["features"]["sync_event_share"]
        self.reset()

    def reset(self):
        self.cls = _Shares()
        self.zones = {z: _Shares() for z in ZONES}
        self.conf, self.missing, self.latency = [], [], []
        self.upright_measurable, self.upright_total = 0, 0
        self.frames = 0
        self.sync_bins = defaultdict(lambda: {"changed": set(), "visible": []})

    def add_frame(self, t: float, states: List[Dict], hand_events: int, frame_h: int, latency_ms: float):
        """states: one dict per visible tracked person (in memory only)."""
        self.frames += 1
        self.latency.append(latency_ms)
        moves = [s["movement"] for s in states if s["movement"] is not None]
        self.cls.add_frame(states, hand_events, moves)
        for z in ZONES:
            zs = [s for s in states if zone_of(s["y"] / frame_h, self.cfg) == z]
            zm = [s["movement"] for s in zs if s["movement"] is not None]
            self.zones[z].add_frame(zs, sum(s["hand_event"] for s in zs), zm)
        for s in states:
            self.conf.append(s["conf"])
            self.missing.append(s["missing"])
            self.upright_total += 1
            self.upright_measurable += s["upright"] is not None
        b = self.sync_bins[int(t // self.bin_s)]
        b["visible"].append(len(states))
        for s in states:
            if s["head_changed"]:
                b["changed"].add(s["tid"])

    def flush(self) -> Dict:
        res = self.cls.result(self.min_group)
        ok = not res["insufficient"]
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
            "latency_ms_mean": round(float(np.mean(self.latency)), 1) if self.latency else None,
            "latency_ms_p95": round(float(np.percentile(self.latency, 95)), 1) if self.latency else None,
            "sync_peak": round(min(max(shares), 1.0), 3) if ok and shares else None,
            "sync_events": sum(1 for s in shares if s >= self.sync_share) if ok else None,
        })
        zones = {z: self.zones[z].result(self.min_group) for z in ZONES}
        self.reset()
        return {"class": res, "zones": zones}
