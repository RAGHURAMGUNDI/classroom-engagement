"""The main loop: camera(s) -> pose -> features -> class-level indicators -> SQLite.

Frames live only in memory. Nothing visual is ever written to disk.

Per analysed frame:
  pose per camera (F9 dynamic scale / tiling) -> per-person features ->
  occlusion (F2) -> room projection + multi-camera fusion (F2) ->
  teacher separated by position (F4) -> accessibility exclusions (F8) ->
  adaptive head threshold per zone (F6) -> anonymous short tracking ->
  personal reference + probabilities (F8) -> temporal actions (F5) ->
  minute aggregates, phase consistency (F1), synchrony (F3), spatial cells (F7),
  response series (F4), change-point bins (F10) -> adaptive sampling (F9).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple
from urllib.parse import urlparse

import numpy as np

from . import privacy, storage
from .aggregate import MinuteAggregator, zone_of
from .config import project_path
from .features import PersonFeatures, movement, person_features
from .pose import build_pose
from .research import actions as f05
from .research import baseline as f06
from .research import changepoint as f10
from .research import context as f01
from .research import fusion as f02
from .research import response as f04
from .research import sampling as f09
from .research import spatial as f07
from .research import synchrony as f03
from .research import uncertainty as f08
from .tracking import Tracker

try:
    import psutil
except ImportError:  # optional
    psutil = None


# ---------------------------------------------------------------- video input

def _open_one(src):
    import cv2

    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return cv2.VideoCapture(int(src)), "webcam"
    if isinstance(src, str) and src.lower().startswith(("rtsp://", "http://", "https://")):
        return cv2.VideoCapture(src), "stream"
    path = project_path(str(src))
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    return cv2.VideoCapture(str(path)), "file"


def open_sources(inputs: Sequence) -> Tuple[Iterator[Tuple[float, List[np.ndarray]]], str]:
    """Yield (t, [frame per camera]). Files are read in lock-step by video time."""
    import cv2

    caps = [_open_one(s) for s in inputs]
    for (cap, _), s in zip(caps, inputs):
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {s}")
    kind = caps[0][1]

    def gen():
        fps = [(c.get(cv2.CAP_PROP_FPS) or 30.0) for c, _ in caps]
        idx, start = 0, time.time()
        last = [None] * len(caps)
        try:
            while True:
                t = idx / fps[0] if kind == "file" else time.time() - start
                ok_all = True
                for i, (cap, k) in enumerate(caps):
                    if k == "file":  # advance this file to time t
                        while cap.get(cv2.CAP_PROP_POS_FRAMES) / fps[i] <= t + 1e-9:
                            ok, fr = cap.read()
                            if not ok:
                                ok_all = False
                                break
                            last[i] = fr
                    else:
                        ok, fr = cap.read()
                        ok_all = ok_all and ok
                        last[i] = fr if ok else last[i]
                if not ok_all or any(f is None for f in last):
                    break
                idx += 1
                yield t, list(last)
        finally:
            for cap, _ in caps:
                cap.release()

    return gen(), kind


def synthetic_source(minutes: float, fps: float = 6.0, cameras: int = 1, size=(720, 1280)):
    """Blank frames at fixed timestamps. Only for demos/tests with the simulator."""
    frame = np.zeros((size[0], size[1], 3), dtype=np.uint8)
    for i in range(int(minutes * 60 * fps)):
        yield i / fps, [frame] * cameras


# ------------------------------------------------------------- system health

def _gpu_util() -> Optional[float]:
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=3).stdout
        vals = [float(v) for v in out.split() if v.strip()]
        return round(sum(vals) / len(vals), 1) if vals else None
    except Exception:
        return None


def _health() -> Dict[str, Optional[float]]:
    if psutil is None:
        return {"cpu_pct": None, "mem_mb": None, "gpu_pct": _gpu_util()}
    proc = psutil.Process(os.getpid())
    return {"cpu_pct": psutil.cpu_percent(interval=None),
            "mem_mb": round(proc.memory_info().rss / 1e6, 1), "gpu_pct": _gpu_util()}


# --------------------------------------------------------------- camera specs

def camera_specs(cfg: Dict) -> List[Dict]:
    """One dict per camera: input, role ('front' judges posture, 'aux' adds coverage), homography."""
    cams = cfg.get("cameras") or []
    if not cams:
        cams = [{"input": cfg["source"]["input"], "role": "front", "room_points": cfg.get("room", {}).get("room_points")}]
    specs = []
    for c in cams:
        h = None
        if c.get("homography") is not None:
            h = np.asarray(c["homography"], float)
        elif c.get("room_points"):
            h = f02.homography_from_points(c["room_points"]["image"], c["room_points"]["room"])
        specs.append({"input": c.get("input"), "role": c.get("role", "front"), "h": h})
    return specs


# ------------------------------------------------------------ session processor

class SessionProcessor:
    def __init__(self, cfg: Dict, con, sid: int, specs: List[Dict]):
        self.cfg, self.con, self.sid, self.specs = cfg, con, sid, specs
        self.min_group = cfg["privacy"]["min_group_size"]
        self.tracker = Tracker(cfg)
        self.agg = MinuteAggregator(cfg)
        self.actions = f05.ActionCounter(cfg, self._skeleton_model())
        self.sync = f03.SynchronyCollector(cfg)
        self.spatial = f07.SpatialCollector(cfg)
        self.consistency = f01.PhaseConsistency()
        self.thresholds = f06.AdaptiveThresholds(cfg)
        b = cfg.get("baseline", {})
        self.ewma = {k: f06.EWMABaseline(b.get("ewma_alpha", 0.2)) for k in ("head_up", "facing_front", "movement")}
        cp = cfg.get("changepoint", {})
        self.cusum = {k: f10.Cusum(cp.get("cusum_k", 0.5), cp.get("cusum_h", 5.0)) for k in ("head_up", "facing_front", "movement")}
        self.bins = f10.BinSeries(cp.get("bin_s", 10), ["head_up", "facing_front", "looking_down", "movement"])
        self.response = f04.ResponseMapper(cfg)
        self.teacher_det = f04.TeacherEventDetector(cfg)
        self.sampler = f09.AdaptiveSampler(cfg)
        self.resolution = f09.DynamicResolution(cfg)
        self.schedule = self._schedule()
        self.events_ext = self._external_events()
        self._ext_i = 0
        self.minute_rows: List[Dict] = []
        self.fusion_acc: List[Dict] = []
        self.teacher_events_minute = 0
        self.processed = 0
        self.minute_wall = time.perf_counter()
        self.last_sw: List[float] = []

    # -- setup helpers
    def _skeleton_model(self):
        path = self.cfg.get("actions", {}).get("model_onnx")
        return f05.SkeletonModel(str(project_path(path))) if path else None

    def _schedule(self) -> Optional[f01.Schedule]:
        c = self.cfg.get("context", {})
        if c.get("schedule"):
            return f01.Schedule([tuple(r) for r in c["schedule"]])
        if c.get("schedule_csv"):
            return f01.Schedule.from_csv(project_path(c["schedule_csv"]))
        return None

    def _external_events(self) -> List[Tuple[float, str]]:
        t = self.cfg.get("teacher", {})
        ev = list(t.get("events") or [])
        if t.get("events_csv"):
            ev += f04.load_events(project_path(t["events_csv"]))
        return sorted((float(a), str(b)) for a, b in ev)

    # -- per frame
    def process(self, t: float, results: List[Tuple[np.ndarray, np.ndarray]], hws: List[Tuple[int, int]],
                latency_ms: float) -> None:
        cfg = self.cfg
        views: List[List[PersonFeatures]] = []
        for cam, ((kps, scores), hw) in enumerate(zip(results, hws)):
            people = [p for p in (person_features(k, s, cfg, cam, hw) for k, s in zip(kps, scores)) if p]
            f02.estimate_occlusion(people)
            f02.project(people, self.specs[cam]["h"] if cam < len(self.specs) else None)
            if cam < len(self.specs) and self.specs[cam]["role"] == "aux":
                for p in people:            # side views cannot judge "facing the board"
                    p.facing_front, p.yaw = None, None
                    p.occlusion = min(1.0, p.occlusion + 0.35)  # prefer front views unless clearly better
            views.append(people)

        # Teacher (by position only), removed from student lists
        tcfg = cfg.get("teacher", {})
        teacher = f04.pick_teacher([p for v in views for p in v], tcfg.get("region"), tcfg.get("camera", 0))
        if teacher is not None:
            views = [[p for p in v if p is not teacher] for v in views]
        for ev in self.teacher_det.update(t, teacher):
            self._event(t, ev, "skeleton")
        while self._ext_i < len(self.events_ext) and self.events_ext[self._ext_i][0] <= t:
            self._event(*self.events_ext[self._ext_i], "log")
            self._ext_i += 1

        multi = len(views) > 1 and all(s["h"] is not None for s in self.specs[:len(views)])
        people = f02.fuse(views, cfg.get("room", {}).get("fusion_radius_m", 0.45)) if multi else [p for v in views for p in v]
        self.fusion_acc.append(f02.fusion_stats(people))
        excl = cfg.get("accessibility", {}).get("exclude_regions") or []

        for p in people:
            p.excluded = f08.in_regions(p, excl)
            zone = zone_of(p.y_norm, cfg, p.room)
            self.thresholds.observe(t, zone, p.pitch)
            if p.pitch is not None:
                p.head_up = bool(p.pitch >= self.thresholds.get(zone))

        states = []
        hand_onsets = 0
        for tr, prev, dt in self.tracker.update(people, t):
            p = tr.last
            zone = zone_of(p.y_norm, cfg, p.room)
            thr = f08.personal_head_threshold(tr.pitch_obs, self.thresholds.get(zone), cfg)
            if p.pitch is not None:
                p.head_up = bool(p.pitch >= thr)
                h = tr.history[-1]
                tr.history[-1] = (h[0], h[1], p.head_up, h[3])
            probs = f08.person_probabilities(p, cfg, thr)
            onsets = self.actions.update(tr, t, count=(len(self.specs) == 1 or p.cam == 0))
            hand_onsets += int(onsets["hand_raise"])
            head_up = Tracker.smoothed(tr, 2)
            states.append({
                "tid": tr.tid,  # temporary, in memory only
                "zone": zone, "x_norm": p.x_norm, "y_norm": p.y_norm, "room": p.room,
                "facing_front": Tracker.smoothed(tr, 1), "head_up": head_up,
                "looking_down": None if head_up is None else (not head_up),
                "upright": Tracker.smoothed(tr, 3),
                "p_head_up": probs["head_up"], "p_looking_down": probs["looking_down"], "p_facing": probs["facing_front"],
                "movement": movement(prev, p, dt) if prev is not None else None,
                "hand_onset": int(onsets["hand_raise"]),
                "head_changed": self.tracker.head_changed(tr, t),
                "conf": p.conf_mean, "missing": p.missing_share, "excluded": p.excluded,
            })

        self.agg.add_frame(t, states, latency_ms)
        self.consistency.add_frame(states)
        self.sync.add_frame(t, states)
        win = self.spatial.add_frame(t, states)
        if win:
            self._save_spatial(win)

        posture = [s for s in states if not s["excluded"]]
        mean = lambda key: (float(np.mean([s[key] for s in posture if s.get(key) is not None]))
                            if any(s.get(key) is not None for s in posture) and len(posture) >= self.min_group else None)
        cls = {"head_up": mean("p_head_up"), "facing_front": mean("p_facing"),
               "looking_down": mean("p_looking_down"), "movement": mean("movement")}
        self.response.add_frame(t, cls)
        self.bins.add(t, cls)
        self.last_sw = [p.shoulder_width for p in people if p.cam == 0]
        self.processed += 1
        return cls

    def _event(self, t: float, kind: str, source: str):
        self.response.add_event(t, kind)
        self.teacher_events_minute += 1
        self.con.execute("INSERT INTO event_log (session_id, t_s, event_type, source) VALUES (?,?,?,?)",
                         (self.sid, t, kind, source))

    def next_interval(self, latency_ms: float, cls: Optional[Dict]) -> Tuple[float, float, bool]:
        share = cls.get("head_up") if cls else None
        mv = cls.get("movement") if cls else None
        dt = self.sampler.update(latency_ms, share, mv)
        scale, tiles = self.resolution.update(self.last_sw, latency_ms)
        return dt, scale, tiles

    def _save_spatial(self, win: Dict):
        storage.save_rows(self.con, "spatial_windows", self.sid, [win])
        storage.save_rows(self.con, "spatial_cells", self.sid,
                          [dict(c, window_start_s=win["window_start_s"]) for c in win["cells"]])

    # -- per minute
    def flush_minute(self, m: int, quiet: bool = True) -> Dict:
        data = self.agg.flush()
        c = data["class"]
        wall = time.perf_counter() - self.minute_wall
        c["fps"] = round(self.processed / wall, 2) if wall > 0 else None
        c.update(_health())
        c.update(self.sync.flush())
        c.update(self.actions.flush())
        c["hand_raises"] = c.get("act_hand_raise") if not c["insufficient"] else None
        c.update(self.teacher_det.minute_stats())
        c["teacher_events"] = self.teacher_events_minute
        c.update(self.sampler.minute_stats())
        c.update(self.resolution.minute_stats())
        fa = [f for f in self.fusion_acc if f["occlusion_pct"] is not None]
        c["occlusion_pct"] = round(float(np.mean([f["occlusion_pct"] for f in fa])), 1) if fa else None
        c["multi_view_pct"] = round(float(np.mean([f["multi_view_pct"] for f in fa])), 1) if fa else None
        c["cameras"] = len(self.specs)

        # F1 phase
        if self.schedule and self.schedule.majority(m * 60, (m + 1) * 60):
            c["phase"], c["phase_source"], c["phase_confidence"] = self.schedule.majority(m * 60, (m + 1) * 60), "schedule", 1.0
        elif self.cfg.get("context", {}).get("infer", True) and not c["insufficient"]:
            c["phase"], c["phase_confidence"] = f01.infer_phase(c, self.cfg)
            c["phase_source"] = "inferred"
        c["phase_consistent_pct"] = self.consistency.share(c["phase"]) if c.get("phase") and not c["insufficient"] else None
        self.consistency.reset()

        # F6 adaptive baseline and F10 online alerts
        c["head_up_threshold"] = round(float(np.mean(list(self.thresholds.thresholds.values()))), 3)
        for k, col in (("head_up", "head_up_pct"), ("facing_front", "facing_front_pct"), ("movement", "movement")):
            c[f"z_{k}"] = self.ewma[k].update(c.get(col))
            c[f"cusum_{k}"] = self.cusum[k].update(c.get(col))

        storage.save_minute(self.con, self.sid, m, data)
        self.minute_rows.append(c)
        self.fusion_acc, self.teacher_events_minute, self.processed = [], 0, 0
        self.minute_wall = time.perf_counter()
        if not quiet:
            msg = "insufficient data" if c["insufficient"] else (
                f"phase {c.get('phase')} | facing {c['facing_front_pct']}% | head up {c['head_up_pct']}% "
                f"[{c.get('head_up_ci_low')}-{c.get('head_up_ci_high')}] | hands {c['hand_raises']}")
            print(f"minute {m:>3}: people {c['people_mean']:>5} | {msg} | {c['fps']} fps")
        return c

    # -- end of session
    def finish(self) -> Dict:
        win = self.spatial.flush()
        if win:
            self._save_spatial(win)
        cp = self.cfg.get("changepoint", {})
        changes = []
        for ind in ("head_up", "facing_front", "looking_down", "movement"):
            ts, vals = self.bins.series(ind)
            scale = 1.0 if ind == "movement" else 100.0
            min_delta = cp.get("min_delta_movement", 0.03) if ind == "movement" else cp.get("min_delta_pct", 8) / 100
            for ch in f10.detect_changes(ts, vals, cp.get("penalty_beta", 3.0), cp.get("min_segment_bins", 6),
                                         cp.get("min_strength", 3.0), min_delta):
                changes.append({"indicator": ind, "t_s": round(ch["t_s"], 1),
                                "mean_before": round(ch["mean_before"] * scale, 3),
                                "mean_after": round(ch["mean_after"] * scale, 3),
                                "delta": round(ch["delta"] * scale, 3), "strength": round(ch["strength"], 2)})
        storage.save_rows(self.con, "change_points", self.sid, changes)
        resp = self.response.summarise()
        storage.save_rows(self.con, "response_events", self.sid, resp)
        key = self.cfg.get("baseline", {}).get("context_key")
        if key:
            per = {k: [r.get(k) for r in self.minute_rows if not r.get("insufficient")]
                   for k in ("facing_front_pct", "head_up_pct", "looking_down_pct", "movement", "hand_raises")}
            f06.update_profile(self.con, key, per)
        self.tracker.reset()
        return {"change_points": changes, "responses": resp}


# ------------------------------------------------------------------ main loop

def run(cfg: Dict, frames=None, source_kind: Optional[str] = None, preview: bool = False,
        quiet: bool = False, sim=None) -> int:
    """Process a source and return the new session id."""
    specs = camera_specs(cfg)
    if cfg["privacy"]["block_network"]:
        allowed = [urlparse(s["input"]).hostname for s in specs
                   if isinstance(s["input"], str) and "://" in s["input"]]
        privacy.enable([h for h in allowed if h])  # approved IP cameras only

    pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]), sim)
    if frames is None:
        frames, source_kind = open_sources([s["input"] for s in specs])

    con = storage.connect(project_path(cfg["storage"]["database"]))
    purged = storage.purge_older_than(con, cfg["privacy"].get("retention_days"))
    if purged and not quiet:
        print(f"Retention policy: deleted {purged} old session(s).")
    settings = {k: cfg.get(k) for k in ("features", "zones", "context", "baseline", "spatial", "sampling",
                                         "resolution", "changepoint", "uncertainty", "accessibility")}
    settings["min_group_size"] = cfg["privacy"]["min_group_size"]
    settings["cameras"] = len(specs)
    sid = storage.start_session(con, cfg["source"]["label"], source_kind or "unknown", pose.name, pose.device, settings)

    proc = SessionProcessor(cfg, con, sid, specs)
    max_min = cfg["source"].get("max_minutes")
    next_t, minute, scale, tiles = 0.0, 0, 1.0, False
    if psutil:
        psutil.cpu_percent(interval=None)
    summary = {}
    try:
        for t, frame_list in frames:
            if t + 1e-9 < next_t:
                continue
            if max_min and t >= max_min * 60:
                break
            while t >= (minute + 1) * 60:
                proc.flush_minute(minute, quiet)
                minute += 1
            t0 = time.perf_counter()
            results = [pose(fr, t=t, cam=i, scale=scale, tiles=tiles) if pose.name == "synthetic" else
                       pose(fr, scale=scale, tiles=tiles) for i, fr in enumerate(frame_list)]
            latency_ms = (time.perf_counter() - t0) * 1000
            cls = proc.process(t, results, [fr.shape[:2] for fr in frame_list], latency_ms)
            dt, scale, tiles = proc.next_interval(latency_ms, cls)
            next_t = t + dt
            if preview:
                _show_preview(frame_list[0], *results[0], cfg)
            del frame_list  # frames are never kept or saved
    except KeyboardInterrupt:
        if not quiet:
            print("\nStopped by user. Saving the last minute...")
    finally:
        if proc.agg.frames:
            proc.flush_minute(minute, quiet)
        summary = proc.finish()
        storage.end_session(con, sid)
        con.close()
        if preview:
            try:
                import cv2
                cv2.destroyAllWindows()
            except Exception:
                pass
    if not quiet and summary:
        print(f"Change points found: {len(summary['change_points'])} | response summaries: {len(summary['responses'])}")
    return sid


def _show_preview(frame, kps, scores, cfg) -> None:
    """Live debug window on your own screen. Shown only, never saved."""
    import cv2

    img = frame.copy()
    thr = cfg["features"]["keypoint_conf"]
    for k, s in zip(kps, scores):
        for (x, y), c in zip(k[:11], s[:11]):
            if c >= thr:
                cv2.circle(img, (int(x), int(y)), 3, (0, 200, 255), -1)
    cv2.imshow("Preview (not saved) - press q to stop", img)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        raise KeyboardInterrupt
