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

from . import disclosure, netaudit, privacy, shutdown, storage
from .audio.activity import AudioActivity
from .research import multimodal as fmm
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

class LatestFrameCapture:
    """Wraps a live capture so read() always returns the NEWEST frame.

    Without this, OpenCV buffers frames from a live camera; when inference is slower
    than the camera frame rate the app works on frames that get older and older
    (it "falls behind live"). A background thread keeps reading and keeps only the
    latest frame. read() waits for a frame newer than the last one returned; if none
    arrives within stall_s seconds, or the stream ends, it returns (False, None) so the
    caller's reconnect logic takes over. Frames are kept in memory only, never saved.

    Counters for live-speed checks (no image content): ``received`` frames read from the
    camera, ``skipped`` frames replaced before anyone used them, ``given`` frames handed
    out, and ``last_age_s`` how long the frame handed out last had waited in memory.
    """

    def __init__(self, cap, stall_s: float = 5.0, clock=time.time):
        import threading

        self._cap, self.stall_s, self._clock = cap, stall_s, clock
        self._cond = threading.Condition()
        self._frame, self._seq, self._given, self._ended = None, 0, 0, False
        self._arrived = None              # clock() when the newest frame came in
        self.skipped = 0                  # frames dropped because processing was slower
        self.given = 0
        self.last_age_s = None
        self._stop = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        if cap.isOpened():
            self._thread.start()
        else:
            self._ended = True

    def _loop(self):
        try:
            while not self._stop:
                ok, fr = self._cap.read()
                with self._cond:
                    if not ok:
                        return
                    if self._seq > self._given:
                        self.skipped += 1
                    self._frame, self._seq, self._arrived = fr, self._seq + 1, self._clock()
                    self._cond.notify_all()
        finally:
            with self._cond:
                self._ended = True
                self._cond.notify_all()
            # The reader thread owns the capture and is the only one that releases it: releasing it
            # from another thread while read() runs left the thread stuck in native code, and the
            # process aborted at exit ("FATAL: exception not rethrown", live test 2026-12-28).
            self._cap.release()

    def isOpened(self):
        return self._cap.isOpened() and not self._ended

    def read(self):
        with self._cond:
            if not self._cond.wait_for(lambda: self._seq > self._given or self._ended, self.stall_s):
                return False, None                      # stalled: treat as a dropped stream
            if self._seq <= self._given:                # ended with nothing new
                return False, None
            self._given = self._seq
            self.given += 1
            self.last_age_s = max(0.0, self._clock() - self._arrived)
            return True, self._frame

    @property
    def received(self) -> int:
        return self._seq

    def stats(self) -> dict:
        """Counts only (no frames): received, given, skipped and the last frame's wait in seconds."""
        with self._cond:
            return {"received": self._seq, "given": self.given, "skipped": self.skipped,
                    "last_age_s": self.last_age_s}

    def get(self, prop):
        return self._cap.get(prop)

    def release(self, wait_s: float = 5.0):
        """Stop reading. The background thread releases the camera itself after its current read;
        this waits up to wait_s for that (a live stream delivers the next frame within a fraction of
        a second; a dead one is released when its read times out)."""
        self._stop = True
        if self._thread.is_alive():
            self._thread.join(timeout=wait_s)
        elif not self._thread.ident:          # never started (camera did not open)
            self._cap.release()

    @property
    def reader_alive(self) -> bool:
        return self._thread.is_alive()


def _open_one(src, latest_frame: bool = True):
    import cv2

    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        cap = cv2.VideoCapture(int(src))
        return (LatestFrameCapture(cap) if latest_frame else cap), "webcam"
    if isinstance(src, str) and src.lower().startswith(("rtsp://", "http://", "https://")):
        cap = cv2.VideoCapture(src)
        return (LatestFrameCapture(cap) if latest_frame else cap), "stream"
    path = project_path(str(src))
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")
    return cv2.VideoCapture(str(path)), "file"


def open_sources(inputs: Sequence, offsets: Optional[Sequence[float]] = None, reconnect_timeout_s: float = 120.0,
                 opener=None, sleep=time.sleep, clock=time.time, max_retry_wait_s: float = 3.0
                 ) -> Tuple[Iterator[Tuple[float, List[np.ndarray]]], str]:
    """Yield (t, [frame per camera]). Files are read in lock-step by video time.

    offsets[i] (seconds): camera i's recording shows the same moment offsets[i] later
    than camera 0's (e.g. it started earlier or lags). File i is read at t + offsets[i].
    Measure it with estimate_camera_offsets.py. Live streams are read as they arrive
    (offset correction for live streams is not implemented yet: see collaboration/ROADMAP.md).

    Live streams that drop are re-opened with growing waits between tries (1, 2, then every
    max_retry_wait_s seconds, default 3). The live test on 2026-12-28 used up to 8 s and a 20 s
    outage was recorded as 26 s: the camera was back but the next try was still seconds away.
    While a camera is down its frame is None (the pipeline treats it as "no people seen"
    and records the outage). The session stops only if a camera stays down longer than
    reconnect_timeout_s. The dropout seconds are available as gen.dropout_s.
    """
    offsets = list(offsets or [0.0] * len(inputs))
    opener = opener or _open_one
    import cv2

    caps = [list(opener(s)) for s in inputs]
    for (cap, _), s in zip(caps, inputs):
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {s}")
    kind = caps[0][1]
    state = {"dropout_s": [0.0] * len(caps), "reconnects": [0] * len(caps),
             # live-speed counters (numbers only): when each camera's newest frame was handed over,
             # how long it had waited in the newest-frame reader, and frames that reader skipped
             "got_at": [None] * len(caps), "frame_age_s": [None] * len(caps),
             "skipped_done": [0] * len(caps), "caps": caps}

    def reopen(i):
        state["skipped_done"][i] += int(getattr(caps[i][0], "skipped", 0) or 0)
        caps[i][0].release()
        caps[i] = list(opener(inputs[i]))
        return caps[i][0].isOpened()

    def gen():
        fps = [(c.get(cv2.CAP_PROP_FPS) or 30.0) for c, _ in caps]
        idx, start = 0, clock()
        last = [None] * len(caps)
        down_since = [None] * len(caps)
        state["down_since"] = down_since          # ongoing outages, so the last minute can count them
        state["clock"] = clock
        next_try = [0.0] * len(caps)
        backoff = [1.0] * len(caps)
        try:
            while True:
                t = idx / fps[0] if kind == "file" else clock() - start
                ok_all = True
                for i, (cap, k) in enumerate(caps):
                    if k == "file":  # advance this file to time t
                        while cap.get(cv2.CAP_PROP_POS_FRAMES) / fps[i] <= t + offsets[i] + 1e-9:
                            ok, fr = cap.read()
                            if not ok:
                                ok_all = False
                                break
                            last[i] = fr
                        continue
                    now = clock()
                    if down_since[i] is not None:
                        if now - down_since[i] > reconnect_timeout_s:
                            raise CameraLost(f"Camera {i} has been unreachable for more than "
                                               f"{reconnect_timeout_s:.0f} s; stopping (data so far is saved).")
                        if now >= next_try[i] and reopen(i):
                            state["dropout_s"][i] += now - down_since[i]
                            state["reconnects"][i] += 1
                            down_since[i], backoff[i] = None, 1.0
                        else:
                            if now >= next_try[i]:
                                next_try[i] = now + backoff[i]
                                backoff[i] = min(backoff[i] * 2, max_retry_wait_s)
                            last[i] = None
                            continue
                    ok, fr = caps[i][0].read()
                    if ok:
                        last[i] = fr
                        state["got_at"][i] = clock()
                        state["frame_age_s"][i] = getattr(caps[i][0], "last_age_s", None)
                    else:                       # stream dropped: start reconnecting
                        down_since[i], next_try[i], last[i] = now, now + backoff[i], None
                if not ok_all:
                    break
                idx += 1
                if kind == "file" and any(f is None for f in last):
                    continue  # a camera with a negative offset has no frame yet
                if kind != "file" and all(f is None for f in last):
                    sleep(0.2)
                    continue  # every camera is down: wait
                yield t, list(last)
        finally:
            for cap, _ in caps:
                cap.release()

    g = gen()
    return _SourceIter(g, state), kind


def _outage_total(state) -> float:
    """Camera-outage seconds so far: finished outages plus the ones still going on."""
    total = float(sum(state.get("dropout_s", [])))
    clock = state.get("clock", time.time)
    now = clock()
    for since in state.get("down_since") or []:
        if since is not None:
            total += max(0.0, now - since)
    return total


class CameraLost(RuntimeError):
    """A live camera stayed down longer than source.reconnect_timeout_s."""


def _skipped_total(state) -> int:
    """Frames the newest-frame readers dropped so far (all cameras, re-opened ones included)."""
    caps = state.get("caps") or []
    return int(sum(state.get("skipped_done", [])) + sum(int(getattr(c[0], "skipped", 0) or 0) for c in caps))


def _live_delays(state, results_at: float) -> List[float]:
    """Seconds from each live camera frame's arrival in the app to its pose result: the wait in the
    newest-frame reader plus everything after the hand-over. Camera encoding and network delay are
    not included (they happen before the frame reaches the app). Empty for video files."""
    out = []
    for i, got in enumerate(state.get("got_at") or []):
        if got is None:
            continue
        age = (state.get("frame_age_s") or [None] * (i + 1))[i] or 0.0
        out.append(max(0.0, results_at - got) + float(age))
        state["got_at"][i] = None          # each frame is counted once
    return out


class _SourceIter:
    """Iterator over frames that also exposes camera outage statistics."""

    def __init__(self, gen, state):
        self._gen, self.state = gen, state

    def __iter__(self):
        return self

    def __next__(self):
        return next(self._gen)

    def close(self):
        self._gen.close()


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
        specs.append({"input": c.get("input"), "role": c.get("role", "front"), "h": h,
                      "time_offset_s": float(c.get("time_offset_s") or 0.0),
                      # round 6: camera-specific settings for 2-3 camera fusion (fitted on dev data)
                      "pixel_sigma": c.get("pixel_sigma"), "fusion_weight": float(c.get("fusion_weight", 1.0)),
                      "min_person_score": float(c.get("min_person_score", 0.0))})
    return specs


def fusion_mode(specs: List[Dict]) -> str:
    """'single' (one camera), 'calibrated' (people matched across cameras in room coordinates) or
    'front_camera_only': 2-3 cameras without calibration cannot be matched, so adding their people
    would count a student seen by two cameras twice; the class numbers then come from the front camera."""
    if len(specs) < 2:
        return "single"
    return "calibrated" if all(s.get("h") is not None for s in specs) else "front_camera_only"


def main_camera(specs: List[Dict]) -> int:
    """Index of the first camera with role 'front' (0 if none is marked)."""
    return next((i for i, s in enumerate(specs) if s.get("role", "front") == "front"), 0)


# ------------------------------------------------------------ session processor

class SessionProcessor:
    def __init__(self, cfg: Dict, con, sid: int, specs: List[Dict]):
        self.cfg, self.con, self.sid, self.specs = cfg, con, sid, specs
        self.main_cam = main_camera(specs)   # the 'front' camera: posture, hand raises, fusion preference
        self.min_group = cfg["privacy"]["min_group_size"]
        self.teacher_consent = bool(cfg.get("teacher", {}).get("consent", False))
        self.suppressed_minutes = set()   # minutes whose behaviour was not published (R1)
        self.mm_rows: List = []           # (minute, row, events) for end-of-session smoothing
        self.zone_series: Dict[str, list] = {}
        self.zone_hidden: Dict[int, set] = {}
        self.camera_dropout_s = 0.0       # seconds of camera outage in the current minute (reconnection)
        self.camera_reconnects = 0        # camera reconnections in the current minute
        self.frames_skipped = 0           # frames the newest-frame reader dropped in the current minute
        self.live_delays: List[float] = []  # s from frame arrival to pose result (live cameras only)
        self.best_camera_people: List[int] = []  # students seen by the best single camera, per frame
        self.tracker = Tracker(cfg)
        # Round 7: consent-gated individual posture records (OFF by default; refuses to start
        # without an ethics approval reference, a consent list and a seat map).
        from .individual import load_individual
        self.individual = load_individual(cfg, project_path("."))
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
        self.events_minute: List[str] = []          # instructor-marked event kinds this minute
        # Optional audio (off by default; needs audio.enabled AND audio.approved).
        self.audio_feed = None
        self.audio = AudioActivity(cfg)
        self.audio_bins: Dict[int, list] = {}       # 10 s bins: [class speech frames, inst frames, frames]
        mm = cfg.get("multimodal", {})
        self.mm_enabled = mm.get("enabled", True)
        self.mm = fmm.MultimodalPhaseFusion(stay=mm.get("stay", 0.85))
        if mm.get("params_file"):
            self.mm = fmm.load_models(project_path(mm["params_file"]), stay=mm.get("stay", 0.85))
        self.minute_rows: List[Dict] = []
        self.fusion_acc: List[Dict] = []
        self.teacher_events_minute = 0
        self.teacher_kinds_minute = {}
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
    def build_people(self, results, hws, return_views: bool = False):
        """Per-camera features -> occlusion -> room coordinates -> teacher removed -> fused.
        Returns (students, teacher), plus the per-camera views if return_views (used by the
        staged multi-camera test to compare each camera alone with the fused result).
        Used by process(), validate_multicamera.py and staged_multicam_test.py."""
        cfg = self.cfg
        views: List[List[PersonFeatures]] = []
        for cam, ((kps, scores), hw) in enumerate(zip(results, hws)):
            people = [p for p in (person_features(k, s, cfg, cam, hw) for k, s in zip(kps, scores)) if p]
            f02.estimate_occlusion(people)
            rc = cfg.get("room", {})
            sp = self.specs[cam] if cam < len(self.specs) else {}
            f02.project(people, sp.get("h"),
                        sp.get("pixel_sigma") or rc.get("calibration_pixel_sigma", 5.0), rc.get("seat_sigma_m", 0.15))
            if cam < len(self.specs) and self.specs[cam]["role"] == "aux":
                for p in people:            # side views cannot judge "facing the board"
                    p.facing_front, p.yaw = None, None
                    p.occlusion = min(1.0, p.occlusion + 0.35)  # prefer front views unless clearly better
            views.append(people)
        tcfg = cfg.get("teacher", {})
        teacher = f04.pick_teacher([p for v in views for p in v], tcfg.get("region"), tcfg.get("camera", 0))
        if teacher is not None:
            views = [[p for p in v if p is not teacher] for v in views]
        self._view_counts = [len(v) for v in views]   # for the fusion-vs-single-camera check
        multi = len(views) > 1 and all(s["h"] is not None for s in self.specs[:len(views)])
        if return_views:   # copies, because fuse() sets n_views on the views it keeps
            import copy
            alone = [[copy.copy(p) for p in v] for v in views]
        fcfg = cfg.get("fusion") or {}
        radius = cfg.get("room", {}).get("fusion_radius_m", 0.45)
        if multi and fcfg.get("mode", "default") == "adaptive":
            people = f02.adaptive_fuse(views, [s.get("fusion_weight", 1.0) for s in self.specs],
                                       [s.get("min_person_score", 0.0) for s in self.specs],
                                       float(fcfg.get("min_support", 0.0)), radius, main_cam=self.main_cam)
        elif multi:
            people = f02.fuse(views, radius, main_cam=self.main_cam)
        elif len(views) > 1:
            # Not calibrated: nobody can be matched across cameras. Adding the views would count every
            # student seen by two cameras twice, so the class numbers use the front camera only.
            people = list(views[min(self.main_cam, len(views) - 1)])
        else:
            people = list(views[0]) if views else []
        if return_views:
            return people, teacher, alone
        return people, teacher

    def process(self, t: float, results: List[Tuple[np.ndarray, np.ndarray]], hws: List[Tuple[int, int]],
                latency_ms: float) -> None:
        cfg = self.cfg
        people, teacher = self.build_people(results, hws)
        # The teacher is always removed from the student counts. Their own behaviour is
        # analysed only with explicit consent (disclosure rule R6).
        if self.teacher_consent:
            for ev in self.teacher_det.update(t, teacher):
                self._event(t, ev, "skeleton")
        while self._ext_i < len(self.events_ext) and self.events_ext[self._ext_i][0] <= t:
            self._event(*self.events_ext[self._ext_i], "log")
            self.events_minute.append(self.events_ext[self._ext_i][1])
            self._ext_i += 1
        self.fusion_acc.append(f02.fusion_stats(people))
        self.best_camera_people.append(max(getattr(self, "_view_counts", None) or [0]))
        excl = cfg.get("accessibility", {}).get("exclude_regions") or []

        for p in people:
            p.excluded = f08.in_regions(p, excl)
            zone = zone_of(p.y_norm, cfg, p.room)
            self.thresholds.observe(t, zone, p.pitch)
            if p.pitch is not None:
                p.head_up = bool(p.pitch >= self.thresholds.get(zone))

        if self.individual is not None:
            self.individual.update(t, [p for p in people if not p.excluded])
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
            # Actions are counted from the main camera only (multi-camera) and never for
            # people in an accessibility-excluded area.
            onsets = self.actions.update(tr, t, count=(len(self.specs) == 1 or p.cam == self.main_cam) and not p.excluded)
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
        self.sync.add_frame(t, [s for s in states if not s["excluded"]])
        win = self.spatial.add_frame(t, states)
        if win:
            self._save_spatial(win)

        posture = [s for s in states if not s["excluded"]]
        def mean(key):
            # Class value for this frame only if at least k people were actually measured
            # for this indicator (rule R1 applied per frame, before change points/responses).
            vals = [s[key] for s in posture if s.get(key) is not None]
            return float(np.mean(vals)) if len(vals) >= self.min_group else None
        cls = {"head_up": mean("p_head_up"), "facing_front": mean("p_facing"),
               "looking_down": mean("p_looking_down"), "movement": mean("movement")}
        self.response.add_frame(t, cls)
        # zone series for Teaching Strategy Analytics (in memory; R1 per frame and zone)
        for z in ("front", "middle", "back"):
            zv = [s_["p_head_up"] for s_ in posture if s_["zone"] == z and s_.get("p_head_up") is not None]
            self.zone_series.setdefault(z, []).append((t, float(np.mean(zv)) if len(zv) >= self.min_group else None))
        self.bins.add(t, cls)
        self.last_sw = [p.shoulder_width for p in people if p.cam == self.main_cam]
        self.processed += 1
        return cls

    def _event(self, t: float, kind: str, source: str):
        self.response.add_event(t, kind)
        self.teacher_events_minute += 1
        if source == "skeleton":
            self.teacher_kinds_minute[kind] = self.teacher_kinds_minute.get(kind, 0) + 1
        # Event times detected from the teacher's own skeleton describe one person, so
        # they stay in memory (for the class-level response summary) and are never stored.
        if source != "skeleton":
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
    def add_audio(self, t_video: float) -> None:
        """Pull audio activity up to video time t (frames are VAD results, never samples)."""
        if self.audio_feed is None:
            return
        for tv, inst, room in self.audio_feed.pull_until(t_video):
            self.audio.add(tv, inst, room)
            b = self.audio_bins.setdefault(int(tv // 10), [0, 0, 0])
            th = self.audio.theta
            b[0] += int(room is not None and room[0] >= th and not (inst is not None and inst[0] >= th))
            b[1] += int(inst is not None and inst[0] >= th)
            b[2] += 1

    def audio_series(self, which: str = "class"):
        """10 s bins of class-only speech share (or instructor speech share), for response curves."""
        ks = sorted(self.audio_bins)
        i = 0 if which == "class" else 1
        return [(k + 0.5) * 10 for k in ks], [self.audio_bins[k][i] / self.audio_bins[k][2]
                                              if self.audio_bins[k][2] else None for k in ks]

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
        c["teacher_gesture_events"] = self.teacher_kinds_minute.get("teacher_gesture", 0)
        c.update(self.sampler.minute_stats())
        c.update(self.resolution.minute_stats())
        fa = [f for f in self.fusion_acc if f["occlusion_pct"] is not None]
        c["occlusion_pct"] = round(float(np.mean([f["occlusion_pct"] for f in fa])), 1) if fa else None
        c["multi_view_pct"] = round(float(np.mean([f["multi_view_pct"] for f in fa])), 1) if fa else None
        c["cameras"] = len(self.specs)
        c["camera_dropout_s"] = round(self.camera_dropout_s, 1)
        self.camera_dropout_s = 0.0
        # live speed and reliability for the class-test pass marks (numbers only)
        c["camera_reconnects"] = int(self.camera_reconnects)
        c["frames_skipped"] = int(self.frames_skipped)
        d = self.live_delays
        c["live_delay_s_max"] = round(float(max(d)), 3) if d else None
        c["live_delay_s_p95"] = round(float(np.percentile(d, 95)), 3) if d else None
        b = self.best_camera_people
        c["people_best_camera"] = round(float(np.mean(b)), 2) if b else None
        self.camera_reconnects = self.frames_skipped = 0
        self.live_delays, self.best_camera_people = [], []
        if self.audio_feed is not None:
            c.update(self.audio.flush())
            if not self.audio_feed.available:
                c["audio_available"] = 0     # automatic fallback to vision-only
        if self.mm_enabled:
            r = self.mm.minute(dict(c, minute=m), self.events_minute)
            c["phase_mm"] = fmm.PHASES[int(np.argmax(r["probs"]))]
            c["phase_mm_confidence"] = round(float(np.max(r["probs"])), 3)
            c["phase_mm_entropy"] = round(r["entropy"], 3)
            c["modality_disagreement"] = None if r["disagreement"] is None else round(r["disagreement"], 3)
            c["modality_conflict"] = int(r["conflict"])
            c["modalities_used"] = r["modalities"]
            self.mm_rows.append((m, dict(c), list(self.events_minute)))
        self.events_minute = []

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

        # Disclosure control (src/ceapp/disclosure.py): nothing behavioural about fewer than
        # k people is stored, and suppressed parts cannot be recovered by subtraction.
        disclosure.suppress_minute(c, self.min_group, c.get("behaviour_people") or 0.0,
                                   c.get("_excluded_people"), self.teacher_consent)
        disclosure.suppress_zones(c, data["zones"], self.min_group)
        self.zone_hidden[m] = {z for z, r in data["zones"].items() if r.get("insufficient")}
        # The front-to-back lag compares two zones: only if both zones are published.
        if not {"front", "back"} <= disclosure.published_zones(data["zones"]):
            c["sync_lag_back_s"] = None
        disclosure.coarsen(c)
        if c["insufficient"]:
            self.suppressed_minutes.add(m)
        self.spatial.note_minute(m)
        storage.save_minute(self.con, self.sid, m, data)
        self.minute_rows.append(c)
        self.fusion_acc, self.teacher_events_minute, self.processed = [], 0, 0
        self.teacher_kinds_minute = {}
        self.minute_wall = time.perf_counter()
        if not quiet:
            msg = "insufficient data" if c["insufficient"] else (
                f"phase {c.get('phase')} | facing {c['facing_front_pct']}% | head up {c['head_up_pct']}% "
                f"[{c.get('head_up_ci_low')}-{c.get('head_up_ci_high')}] | hands {c['hand_raises']}")
            print(f"minute {m:>3}: people {c['people_mean']:>5} | {msg} | {c['fps']} fps")
        return c

    # -- end of session
    def _smooth_phases(self) -> None:
        """Forward-backward smoothing of the multimodal phase over the whole lesson; only
        published minutes are used and updated."""
        rows = [(m, r, ev) for m, r, ev in self.mm_rows if m not in self.suppressed_minutes]
        if not rows:
            return
        res = self.mm.session([dict(r, minute=m) for m, r, _ in rows], {m: ev for m, _, ev in rows}, smooth=True)
        for (m, _, _), out in zip(rows, res):
            self.con.execute("UPDATE minutes SET phase_mm=?, phase_mm_confidence=?, phase_mm_entropy=? "
                             "WHERE session_id=? AND minute=?",
                             (out["phase"], round(out["confidence"], 3), round(out["entropy"], 3), self.sid, m))
        self.con.commit()

    def finish(self) -> Dict:
        if self.mm_enabled:
            self._smooth_phases()
        win = self.spatial.flush()
        if win:
            self._save_spatial(win)
        cp = self.cfg.get("changepoint", {})
        changes = []
        # Time-window rule (R4): change points and response summaries use only
        # minutes whose behaviour was published, so a hidden minute cannot be
        # recovered as (segment mean x length) minus the published minutes.
        hidden = self.suppressed_minutes
        self.response.mask(lambda t: int(t // 60) in hidden)
        for ind in ("head_up", "facing_front", "looking_down", "movement"):
            ts, vals = self.bins.series(ind)
            vals = [None if int(t // 60) in hidden else v for t, v in zip(ts, vals)]
            scale = 1.0 if ind == "movement" else 100.0
            min_delta = cp.get("min_delta_movement", 0.03) if ind == "movement" else cp.get("min_delta_pct", 8) / 100
            for ch in f10.detect_changes(ts, vals, cp.get("penalty_beta", 3.0), cp.get("min_segment_bins", 6),
                                         cp.get("min_strength", 2.5), min_delta):
                changes.append({"indicator": ind, "t_s": round(ch["t_s"], 1),
                                "mean_before": round(ch["mean_before"] * scale, 3),
                                "mean_after": round(ch["mean_after"] * scale, 3),
                                "delta": round(ch["delta"] * scale, 3), "strength": round(ch["strength"], 2)})
        storage.save_rows(self.con, "change_points", self.sid, changes)
        resp = self.response.summarise()
        storage.save_rows(self.con, "response_events", self.sid, resp)
        strat = self._strategy()
        key = self.cfg.get("baseline", {}).get("context_key")
        if key:
            per = {k: [r.get(k) for r in self.minute_rows if not r.get("insufficient")]
                   for k in ("facing_front_pct", "head_up_pct", "looking_down_pct", "movement", "hand_raises")}
            f06.update_profile(self.con, key, per, self.sid)
        self.tracker.reset()
        return {"change_points": changes, "responses": resp, "strategy": strat}

    def _strategy(self) -> Optional[Dict]:
        """Teaching Strategy Response Analytics for this lesson (needs teacher.consent: the
        instructor's teaching is what is analysed). Stores class/zone-level summaries only."""
        from .research import strategy as fst
        scfg = self.cfg.get("strategy", {})
        if not (scfg.get("enabled", True) and self.teacher_consent):
            return None
        an = fst.StrategyAnalyzer(self.cfg)
        source = "annotated" if scfg.get("annotations_csv") else "inferred"
        if scfg.get("annotations_csv"):
            segments = fst.read_segments(project_path(scfg["annotations_csv"]))
        else:
            phases = {m: ph for m, ph in self.con.execute(
                "SELECT minute, COALESCE(phase_mm, phase) FROM minutes WHERE session_id=? AND insufficient=0",
                (self.sid,)) if ph}
            segments = fst.infer_segments(phases, [t for t, k in self.events_ext if k == "slide_change"])
        events = list(self.events_ext)
        if scfg.get("events_csv"):
            events += fst.read_events(project_path(scfg["events_csv"]))
        events += fst.onset_events(segments)
        by_type: Dict[str, List[float]] = {}
        for t, k in sorted(events):
            by_type.setdefault(k, []).append(t)
        hidden = self.suppressed_minutes
        series = {}
        for ind in ("head_up", "facing_front", "looking_down", "movement"):
            v = [np.nan if int(t // 60) in hidden else x for t, x in zip(self.response.t, self.response.series[ind])]
            series[("class", ind)] = fst.resample(self.response.t, v, an.h)
        if self.audio_bins:
            ts, vs = self.audio_series("class")
            series[("class", "class_speech")] = fst.resample(
                ts, [np.nan if (x is None or int(t // 60) in hidden) else x for t, x in zip(ts, vs)], an.h)
        for z, pts in self.zone_series.items():
            v = [np.nan if (x is None or int(t // 60) in hidden or z in self.zone_hidden.get(int(t // 60), ()))
                 else x for t, x in pts]
            series[(z, "head_up")] = fst.resample([t for t, _ in pts], v, an.h)
        all_times = [t for t, _ in events]
        resp_rows, curve_rows = [], []
        for etype, times in by_type.items():
            ctx = [fst.activity_at(segments, t - 1) for t in times]
            ctx = max(set(ctx), key=ctx.count) if any(ctx) else None
            for (zone, ind), (gt, gs) in series.items():
                if len(gt) == 0:
                    continue
                r = an.analyse_event_type(gt, gs, times, segments, ctx, all_times)
                if r is None:
                    continue
                scale = 1.0 if ind == "movement" else 100.0
                resp_rows.append({"event_type": etype, "indicator": ind, "zone": zone, "source": source,
                                  "context_activity": ctx, "n_events": r["n_events"], "n_blocks": r["n_blocks"],
                                  "delta": r["delta"] * scale, "ci_low": r["delta_ci"][0] * scale,
                                  "ci_high": r["delta_ci"][1] * scale, "latency_s": r["latency_s"],
                                  "magnitude": None if r["magnitude"] is None else r["magnitude"] * scale,
                                  "duration_s": r["duration_s"], "recovery_s": r["recovery_s"],
                                  "matched_null": None if r["matched_null_mean"] is None else r["matched_null_mean"] * scale,
                                  "excess": None if r["excess"] is None else r["excess"] * scale,
                                  "matched_p": r["matched_p"], "autocorr": r["rho"],
                                  "detected": int(r["detected"])})
                for tau, mval, lo, hi in zip(r["taus"], r["curve"], r["curve_lo"], r["curve_hi"]):
                    if np.isfinite(mval):
                        curve_rows.append({"event_type": etype, "indicator": ind, "zone": zone,
                                           "offset_s": float(tau), "mean": float(mval) * scale,
                                           "ci_low": float(lo) * scale, "ci_high": float(hi) * scale,
                                           "n_events": r["n_events"]})
        cur = self.con.execute("SELECT minute, head_up_pct, looking_down_pct, facing_front_pct, movement, "
                               "audio_class_pct FROM minutes WHERE session_id=? AND insufficient=0", (self.sid,))
        cols = [d[0] for d in cur.description]
        mins = [dict(zip(cols, row)) for row in cur.fetchall()]
        acts = sorted({a for _, _, a in segments})
        comps = []
        for ind in ("head_up_pct", "looking_down_pct", "audio_class_pct"):
            for i, a1 in enumerate(acts):
                for a2 in acts[i + 1:]:
                    c = an.between_activities(mins, segments, ind, a1, a2)
                    if c:
                        comps.append({"indicator": ind, "activity_a": a1, "activity_b": a2, "n_a": c["n_a"],
                                      "n_b": c["n_b"], "diff": c["diff"], "ci_low": c["ci"][0], "ci_high": c["ci"][1]})
        storage.save_rows(self.con, "activity_segments", self.sid,
                          [{"start_s": a, "end_s": b, "activity": act, "source": source} for a, b, act in segments])
        storage.save_rows(self.con, "strategy_responses", self.sid, resp_rows)
        storage.save_rows(self.con, "response_curves", self.sid, curve_rows)
        storage.save_rows(self.con, "activity_comparisons", self.sid, comps)
        return {"segments": len(segments), "responses": len(resp_rows), "source": source}


# ------------------------------------------------------------------ main loop

def run(cfg: Dict, frames=None, source_kind: Optional[str] = None, preview: bool = False,
        quiet: bool = False, sim=None, sim_audio=None) -> int:
    """Process a source and return the new session id.

    Order (review R1-05/R1-08): camera allowlist -> preflight (fail closed) -> Python guard and
    OS socket monitor as context managers, so both are always stopped, also on early failure."""
    specs = camera_specs(cfg)
    # Network cameras must be listed explicitly (privacy.approved_camera_hosts) and be
    # on the private local network; nothing is allowed automatically from a URL.
    approved = cfg["privacy"].get("approved_camera_hosts") or []
    cam_hosts = netaudit.check_camera_inputs([s["input"] for s in specs], approved)
    approved_ips = netaudit.resolve_hosts(cam_hosts)
    audit_on = bool(cfg["privacy"].get("audit_connections", True))
    netaudit.preflight(bool(cfg["privacy"].get("require_offline", False)), audit_on)
    from contextlib import nullcontext
    monitor = netaudit.Monitor(approved_ips, cfg["privacy"].get("audit_interval_s", 1.0)) if audit_on else nullcontext()
    # The Python guard is a second line of defence only; the first is the operating system
    # (docs/offline_deployment.md).
    with privacy.guard(cam_hosts + sorted(approved_ips), active=bool(cfg["privacy"]["block_network"])), \
            monitor as mon, shutdown.stop_signals_as_ctrl_c():
        return _run(cfg, specs, frames, source_kind, preview, quiet, sim, sim_audio, mon)


def _run(cfg, specs, frames, source_kind, preview, quiet, sim, sim_audio, mon) -> int:
    pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]), sim)
    if frames is None:
        frames, source_kind = open_sources([s["input"] for s in specs], [s["time_offset_s"] for s in specs],
                                           cfg["source"].get("reconnect_timeout_s", 120),
                                           max_retry_wait_s=float(cfg["source"].get("reconnect_max_wait_s", 3.0)))

    con = storage.connect(project_path(cfg["storage"]["database"]))
    purged = storage.purge_older_than(con, cfg["privacy"].get("retention_days"))
    fixed = disclosure.sanitize_database(con, cfg["privacy"]["min_group_size"])
    if fixed and not quiet:
        print(f"Privacy: re-suppressed {fixed} stored value(s) written by an older version.")
    if purged and not quiet:
        print(f"Retention policy: deleted {purged} old session(s).")
    settings = {k: cfg.get(k) for k in ("features", "zones", "context", "baseline", "spatial", "sampling",
                                         "resolution", "changepoint", "uncertainty", "accessibility", "audio",
                                         "multimodal")}
    settings["min_group_size"] = cfg["privacy"]["min_group_size"]
    settings["cameras"] = len(specs)
    settings["camera_fusion"] = fusion_mode(specs)
    settings["teacher_consent"] = bool(cfg.get("teacher", {}).get("consent", False))
    # privacy protections in force for this session (for the summary's privacy row)
    settings["privacy_checks"] = {k: cfg["privacy"].get(k) for k in
                                  ("audit_connections", "block_network", "require_offline")}
    sid = storage.start_session(con, cfg["source"]["label"], source_kind or "unknown", pose.name, pose.device, settings)

    proc = SessionProcessor(cfg, con, sid, specs)
    try:
        from .audio.feed import open_audio
        proc.audio_feed = open_audio(cfg, sim_audio=sim_audio, models_dir=project_path(cfg["model"]["models_dir"]))
    except Exception as e:   # audio problems never stop the vision pipeline
        proc.audio_feed = None
        if not quiet:
            print(f"Audio unavailable ({e}); continuing vision-only.")
    max_min = cfg["source"].get("max_minutes")
    next_t, minute, scale, tiles = 0.0, 0, 1.0, False
    dropped_before = 0.0
    counters_before = {"reconnects": 0, "skipped": 0}

    def take_counters(st):
        """Reconnects and skipped frames since the last minute was saved."""
        rec, skp = int(sum(st.get("reconnects", []))), _skipped_total(st)
        proc.camera_reconnects = rec - counters_before["reconnects"]
        proc.frames_skipped = skp - counters_before["skipped"]
        counters_before.update(reconnects=rec, skipped=skp)

    if psutil:
        psutil.cpu_percent(interval=None)
    summary = {}
    end_reason = "completed"
    try:
        for t, frame_list in frames:
            if t + 1e-9 < next_t:
                continue
            if max_min and t >= max_min * 60:
                break
            if mon is not None and getattr(mon, "violation", None):
                raise NetworkViolation(
                    "Stopped: the operating system reports a network connection that is neither local nor an "
                    f"approved classroom camera: {mon.violation}. See docs/offline_deployment.md.")
            while t >= (minute + 1) * 60:
                st = getattr(frames, "state", None)
                if st:
                    total = _outage_total(st)
                    proc.camera_dropout_s, dropped_before = total - dropped_before, total
                    take_counters(st)
                proc.flush_minute(minute, quiet)
                minute += 1
            t0 = time.perf_counter()
            # simulator: camera i's frame is the one captured at t + offset_i (what
            # open_sources does for real files)
            empty = (np.zeros((0, 17, 2)), np.zeros((0, 17)))
            results = [empty if fr is None else
                       pose(fr, t=t + specs[i]["time_offset_s"], cam=i, scale=scale, tiles=tiles)
                       if pose.name == "synthetic" else
                       pose(fr, scale=scale, tiles=tiles) for i, fr in enumerate(frame_list)]
            latency_ms = (time.perf_counter() - t0) * 1000
            st = getattr(frames, "state", None)
            if st and st.get("got_at"):
                proc.live_delays.extend(_live_delays(st, st.get("clock", time.time)()))
            cls = proc.process(t, results, [(720, 1280) if fr is None else fr.shape[:2] for fr in frame_list],
                               latency_ms)
            proc.add_audio(t)
            dt, scale, tiles = proc.next_interval(latency_ms, cls)
            next_t = t + dt
            if preview:
                _show_preview(frame_list[0], *results[0], cfg)
            del frame_list  # frames are never kept or saved
    except shutdown.StoppedBySystem:
        end_reason = "stopped_by_system"
        if not quiet:
            print("\nStopped by the computer (Terminal closed or shutting down). Saving the last minute...")
    except KeyboardInterrupt:
        end_reason = "stopped_by_user"
        if not quiet:
            print("\nStopped by user. Saving the last minute...")
    except NetworkViolation:
        end_reason = "network_violation"
        raise
    except CameraLost:
        end_reason = "camera_lost"
        raise
    except BaseException as e:
        end_reason = f"error: {type(e).__name__}"
        raise
    finally:
        # A second Ctrl+C (or the Terminal closing) must not cut the save short.
        with shutdown.saving(None if quiet else print):
            # Outage seconds of the last (partial) minute, including an outage still going on now
            # (found in the round-5 RTSP benchmark: a 20 s outage was handled but recorded as 0 s).
            st = getattr(frames, "state", None)
            if st:
                proc.camera_dropout_s = max(0.0, _outage_total(st) - dropped_before)
                take_counters(st)
            # Close the cameras now, not whenever the garbage collector gets to the source: left open,
            # their reader threads were still inside FFmpeg when Python exited and the process aborted
            # after the session was saved (live test 2026-12-28, exit code -6).
            close = getattr(frames, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass
            if proc.agg.frames:
                proc.flush_minute(minute, quiet)
            summary = proc.finish()
            if proc.individual is not None:
                from .individual.recorder import purge_old
                out_dir = project_path(cfg["individual"].get("output_dir", "outputs/individual"))
                path = proc.individual.write(out_dir, sid)
                purge_old(out_dir, float(cfg["individual"].get("retention_days", 30)))
                if not quiet:
                    print(f"Individual posture records (consenting students only): {path}")
            storage.end_session(con, sid, end_reason)
            con.close()
            if preview:
                try:
                    import cv2
                    cv2.destroyAllWindows()
                except Exception:
                    pass
    if not quiet and summary:
        print(f"Change points found: {len(summary['change_points'])} | response summaries: {len(summary['responses'])}")
    if cfg.get("strategy", {}).get("auto_report"):
        try:
            from .report import build_report
            out = project_path("outputs") / "reports" / f"session_{sid}.html"
            out.parent.mkdir(parents=True, exist_ok=True)
            c2 = storage.connect(project_path(cfg["storage"]["database"]))
            out.write_text(build_report(c2, sid, cfg["privacy"]["min_group_size"]), encoding="utf-8")
            c2.close()
            if not quiet:
                print(f"Post-lecture report: {out}")
        except Exception as e:
            if not quiet:
                print(f"Report not written: {e}")
    return sid


class NetworkViolation(RuntimeError):
    pass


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
