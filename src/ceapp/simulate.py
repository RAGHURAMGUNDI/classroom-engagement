"""Simulated classroom for tests, validation and dashboard demos.

NOT real data. It produces plausible keypoints for one or two cameras plus the
ground truth (phase, events, true head counts) so each research feature can be
checked against a known answer. It never looks at real images.

Room: x across (0..width_m), d = distance from the board (0..depth_m).
Camera 0 sits at the front looking at the students; camera 1 (optional) sits
on the left wall. Each camera maps floor points to the image with a
homography, and people sit ~1.6 shoulder-widths above their floor point.
"""

from __future__ import annotations

import math
import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

W_IMG, H_IMG = 1280, 720
SHOULDER_M = 0.40


def cam0_h(f=300.0, cx=640.0, xc=5.0, d0=1.0, vh=100.0, h=4.0) -> np.ndarray:
    """Room (x, d) -> image for a front camera looking back at the class."""
    return np.array([[f, cx, cx * d0 - f * xc], [0.0, vh, vh * d0 + f * h], [0.0, 1.0, d0]])


def cam1_h(f=300.0, cx=640.0, dc=5.0, x0=1.0, vh=100.0, h=4.0) -> np.ndarray:
    """Room (x, d) -> image for a camera on the left wall looking across."""
    return np.array([[cx, f, cx * x0 - f * dc], [vh, 0.0, vh * x0 + f * h], [1.0, 0.0, x0]])


def project(h: np.ndarray, x: float, d: float) -> Tuple[float, float, float]:
    """Returns (u, v, w) where w is the projective depth (bigger = further)."""
    v = h @ np.array([x, d, 1.0])
    return v[0] / v[2], v[1] / v[2], v[2]


DEFAULT_SCHEDULE = [  # (start_s, end_s, phase)
    (0, 480, "lecture"), (480, 840, "individual_work"), (840, 1320, "lecture"),
    (1320, 1680, "discussion"), (1680, 1860, "qa"), (1860, 2400, "lecture"),
    (2400, 2700, "individual_work"), (2700, 3000, "lecture"),
]

# Probability of each posture state per phase.
PHASE_MIX = {
    "lecture": {"board": 0.78, "down": 0.17, "turned": 0.05},
    "individual_work": {"board": 0.20, "down": 0.75, "turned": 0.05},
    "discussion": {"board": 0.20, "down": 0.15, "turned": 0.65},
    "qa": {"board": 0.85, "down": 0.10, "turned": 0.05},
    "transition": {"board": 0.40, "down": 0.30, "turned": 0.30},
}


@dataclass
class Student:
    x: float
    d: float
    state: str = "board"
    until: float = 0.0
    hand_until: float = -1.0
    stretch_until: float = -1.0
    stand_until: float = -1.0
    low_head: bool = False         # habitually lower head (accessibility test)
    no_left_arm: bool = False      # left arm never visible (accessibility test)
    turn_dir: float = 1.0
    phase_offset: float = 0.0


@dataclass
class SimClassroom:
    rows: int = 6
    cols: int = 6
    width_m: float = 10.0
    depth_m: float = 10.0
    cameras: int = 1
    teacher: bool = True
    schedule: List[Tuple[float, float, str]] = field(default_factory=lambda: list(DEFAULT_SCHEDULE))
    seed: int = 7
    occlusion_drop: float = 0.6     # chance a heavily covered person is missed by that camera
    response_strength: float = 0.8  # how strongly students look up after a slide change / gesture
    back_lag_s: float = 0.0         # back rows react this much later (synchrony lag tests)
    # Multi-camera realism (review issue 4). Defaults = ideal cameras.
    cam_delay_s: Optional[List[float]] = None    # each camera's latency: its frame shows the world this much earlier
    cam_jitter_s: Optional[List[float]] = None   # extra random 0..jitter latency per frame (fps mismatch, buffering)
    cam_fov_x: Optional[List[Tuple[float, float]]] = None  # visible part of the image width (0..1) per camera

    def __post_init__(self):
        self.rng = np.random.default_rng(self.seed)
        self.H = [cam0_h(), cam1_h()][: self.cameras]
        self.students: List[Student] = []
        xs = np.linspace(1.5, self.width_m - 1.5, self.cols)
        ds = np.linspace(1.5, self.depth_m - 1.0, self.rows)
        for d in ds:
            for x in xs:
                self.students.append(Student(x=float(x + self.rng.normal(0, 0.1)), d=float(d + self.rng.normal(0, 0.05)),
                                             turn_dir=float(self.rng.choice([-1, 1]))))
        self.students[0].low_head = True
        self.students[1].no_left_arm = True
        # Events: slide changes during lecture, teacher gestures during lecture
        self.events: List[Tuple[float, str]] = []
        for s, e, p in self.schedule:
            if p == "lecture":
                t = s + self.rng.uniform(40, 80)
                while t < e - 30:
                    self.events.append((float(t), "slide_change"))
                    t += self.rng.uniform(90, 150)
        self.events.sort()
        self._resp_until = -1.0
        self._resp_start = -1.0
        self.teacher_x = 5.0
        self.teacher_target = 5.0
        self.teacher_gesture_until = -1.0
        self.teacher_events: List[Tuple[float, str]] = []
        self.world_t: Optional[float] = None
        self._hist: deque = deque(maxlen=200)   # (t, students, teacher_x, gesture_until) snapshots

    # --------------------------------------------------------------- truth
    def phase_at(self, t: float) -> str:
        for s, e, p in self.schedule:
            if s <= t < e:
                return p
        return "transition"

    def visible_truth(self) -> int:
        return len(self.students)

    # ---------------------------------------------------------- simulation
    def _step(self, t: float, dt: float):
        phase = self.phase_at(t)
        for ev_t, kind in self.events:
            if ev_t <= t < ev_t + dt + 1e-9 and kind == "slide_change":
                self._resp_start, self._resp_until = ev_t, ev_t + 15
        mix = PHASE_MIX[phase]
        for st in self.students:
            responding = self._resp_start <= t < self._resp_until
            lag = self.back_lag_s * (st.d / self.depth_m)
            if responding and t >= self._resp_start + lag and self.rng.random() < self.response_strength * 0.5:
                st.state, st.until = "board", self._resp_until + self.rng.uniform(2, 8)
            elif t >= st.until:
                st.state = self.rng.choice(list(mix), p=list(mix.values()))
                st.until = t + self.rng.uniform(6, 30)
            p_hand = 0.004 if phase == "qa" else 0.0004
            if st.hand_until < t and self.rng.random() < p_hand * dt * 2:
                st.hand_until = t + self.rng.uniform(1.6, 5)
            if st.stretch_until < t and self.rng.random() < 0.0002 * dt * 2:
                st.stretch_until = t + self.rng.uniform(1.0, 2.0)
            if st.stand_until < t and self.rng.random() < 0.00005 * dt * 2:
                st.stand_until = t + self.rng.uniform(3, 6)
        # Teacher walks between positions and gestures sometimes (lecture/qa)
        if self.teacher:
            if abs(self.teacher_x - self.teacher_target) < 0.05 and self.rng.random() < 0.02 * dt * 2:
                self.teacher_target = float(self.rng.uniform(2, 8))
            step = np.clip(self.teacher_target - self.teacher_x, -1.2 * dt, 1.2 * dt)
            self.teacher_x += float(step)
            if phase in ("lecture", "qa") and self.teacher_gesture_until < t and self.rng.random() < 0.01 * dt * 2:
                self.teacher_gesture_until = t + self.rng.uniform(1.5, 4)
                self.teacher_events.append((t, "teacher_gesture"))

    def advance(self, t: float, dt: float) -> None:
        """Move the simulated world to time t and keep a snapshot (for delayed cameras)."""
        self._step(t, dt)
        self.world_t = t
        self._hist.append((t, [copy.copy(st) for st in self.students], self.teacher_x, self.teacher_gesture_until))

    def _snapshot(self, tw: float):
        best = None
        for snap in self._hist:
            if snap[0] <= tw + 1e-9:
                best = snap
            else:
                break
        return best or self._hist[0]

    def render(self, ci: int, t_capture: float) -> Tuple[np.ndarray, np.ndarray]:
        """What camera ci delivers at capture time t: the world as it was delay(+jitter) earlier."""
        delay = (self.cam_delay_s or [0.0] * 4)[ci]
        jit = (self.cam_jitter_s or [0.0] * 4)[ci]
        tw = t_capture - delay - (self.rng.uniform(0, jit) if jit else 0.0)
        snap_t, students, teacher_x, gesture_until = self._snapshot(tw)
        H = self.H[ci]
        people = []
        for st in students:
            u, v, w = project(H, st.x, st.d)
            sw = SHOULDER_M * 300.0 / w
            k, c = self._skeleton(st, u, v, sw, snap_t, side=(ci == 1))
            people.append((k, c, w))
        if self.teacher and ci == 0:
            u, v, w = project(H, teacher_x, 0.6)
            sw = SHOULDER_M * 300.0 / w
            saved = self.teacher_gesture_until
            self.teacher_gesture_until = gesture_until
            k, c = self._teacher_skeleton(u, v, sw, snap_t)
            self.teacher_gesture_until = saved
            people.append((k, c, w))
        people = self._occlude(people)
        lo, hi = (self.cam_fov_x[ci] if self.cam_fov_x else (0.0, 1.0))
        people = [(k, c) for k, c, _ in people
                  if lo * W_IMG <= k[5][0] < hi * W_IMG and 0 <= k[5][1] < H_IMG]
        if people:
            return np.array([k for k, _ in people]), np.array([c for _, c in people])
        return np.zeros((0, 17, 2)), np.zeros((0, 17))

    def true_count_seen(self, ci_list=None) -> int:
        """People inside at least one camera's field of view (ground truth for counting)."""
        seen = 0
        for st in self.students:
            for ci, H in enumerate(self.H):
                if ci_list is not None and ci not in ci_list:
                    continue
                u, _, w = project(H, st.x, st.d)
                lo, hi = (self.cam_fov_x[ci] if self.cam_fov_x else (0.0, 1.0))
                if lo * W_IMG <= u < hi * W_IMG:
                    seen += 1
                    break
        return seen

    def frame(self, t: float, dt: float) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Advance to time t and return, for each camera, (keypoints (N,17,2), scores (N,17))."""
        self.advance(t, dt)
        return [self.render(ci, t) for ci in range(len(self.H))]

    def _occlude(self, people):
        """Miss some people heavily covered by nearer people (smaller w = nearer)."""
        boxes = []
        for k, c, w in people:
            pts = k[:11]
            boxes.append((pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()))
        keep = []
        for i, (k, c, w) in enumerate(people):
            a = boxes[i]
            area = max((a[2] - a[0]) * (a[3] - a[1]), 1e-6)
            cover = 0.0
            for j, (_, _, wj) in enumerate(people):
                if j == i or wj >= w:
                    continue
                b = boxes[j]
                ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                cover = max(cover, ix * iy / area)
            if cover > 0.5 and self.rng.random() < self.occlusion_drop:
                continue
            if cover > 0.3:
                c = c.copy()
                c[[7, 9]] *= 0.5  # partly hidden arms are less certain
            keep.append((k, c, w))
        return keep

    def _skeleton(self, st: Student, x: float, floor_v: float, sw: float, t: float, side: bool):
        rng = self.rng
        standing = st.stand_until >= t
        y = floor_v - (3.2 if standing else 1.6) * sw
        k = np.zeros((17, 2))
        k[5], k[6] = (x + sw / 2, y), (x - sw / 2, y)
        up_pitch = 0.45 if st.low_head else 0.75
        pitch = {"board": up_pitch, "down": 0.12 if not st.low_head else 0.02, "turned": 0.65}[st.state]
        nose_y = y - pitch * sw
        yaw = 0.0 if st.state != "turned" else 0.4 * sw * st.turn_dir
        k[0] = (x + yaw, nose_y)
        k[1] = (x + yaw + 0.12 * sw, nose_y - 0.08 * sw)
        k[2] = (x + yaw - 0.12 * sw, nose_y - 0.08 * sw)
        k[3] = (x + 0.33 * sw, nose_y)
        k[4] = (x - 0.33 * sw, nose_y)
        k[7], k[8] = (x + 0.6 * sw, y + 0.6 * sw), (x - 0.6 * sw, y + 0.6 * sw)
        k[9], k[10] = (x + 0.35 * sw, y + 0.9 * sw), (x - 0.35 * sw, y + 0.9 * sw)
        if st.state == "down":  # writing: small wrist motion
            k[10] = k[10] + np.array([0.12 * sw * math.sin(2 * math.pi * 0.7 * t + st.x), 0.05 * sw])
        if st.hand_until >= t:
            k[8], k[10] = (x - 0.6 * sw, y - 0.5 * sw), (x - 0.6 * sw, y - 1.4 * sw)
        if st.stretch_until >= t:
            k[7], k[9] = (x + 0.6 * sw, y - 0.5 * sw), (x + 0.6 * sw, y - 1.4 * sw)
            k[8], k[10] = (x - 0.6 * sw, y - 0.5 * sw), (x - 0.6 * sw, y - 1.4 * sw)
        k[11], k[12] = (x + 0.4 * sw, y + 1.5 * sw), (x - 0.4 * sw, y + 1.5 * sw)
        k[13:] = (x, y + 2.5 * sw)
        k += rng.normal(0, 0.03 * sw, size=(17, 2))
        row = st.d / self.depth_m
        c = np.full(17, float(np.clip(0.92 - 0.25 * row, 0.3, 0.95)))
        c[13:] = 0.1
        if st.d > 2.5:
            c[11:13] = 0.2           # hips hidden except front row
        if st.state == "turned":
            c[4 if st.turn_dir > 0 else 3] = 0.2  # far ear hidden
        if st.no_left_arm:
            c[[7, 9]] = 0.05
        if side:
            c[3] = 0.2               # side camera sees one ear only
        return k, c

    def _teacher_skeleton(self, x: float, floor_v: float, sw: float, t: float):
        y = floor_v - 3.5 * sw
        k = np.zeros((17, 2))
        k[5], k[6] = (x + sw / 2, y), (x - sw / 2, y)
        k[0] = (x, y - 0.8 * sw)
        k[1], k[2] = (x + 0.12 * sw, y - 0.9 * sw), (x - 0.12 * sw, y - 0.9 * sw)
        k[3], k[4] = (x + 0.33 * sw, y - 0.8 * sw), (x - 0.33 * sw, y - 0.8 * sw)
        k[7], k[8] = (x + 0.6 * sw, y + 0.7 * sw), (x - 0.6 * sw, y + 0.7 * sw)
        k[9], k[10] = (x + 0.6 * sw, y + 1.4 * sw), (x - 0.6 * sw, y + 1.4 * sw)
        if self.teacher_gesture_until >= t:
            k[8], k[10] = (x - 0.7 * sw, y - 0.3 * sw), (x - 0.9 * sw, y - 0.9 * sw)
        k[11], k[12] = (x + 0.4 * sw, y + 2.0 * sw), (x - 0.4 * sw, y + 2.0 * sw)
        k[13:] = (x, y + 3.0 * sw)
        k += self.rng.normal(0, 0.02 * sw, size=(17, 2))
        c = np.full(17, 0.9)
        return k, c


class SyntheticPose:
    """Pose backend that returns the simulator's keypoints for camera `cam` at time `t`."""

    name = "synthetic"
    device = "cpu"

    def __init__(self, sim: Optional[SimClassroom] = None, **kw):
        self.sim = sim or SimClassroom(**kw)
        self._t = None
        self._cache = None
        self._dt = 0.5

    def __call__(self, frame, t: float = 0.0, cam: int = 0, scale: float = 1.0, tiles: bool = False):
        """t = capture time of this camera's frame (after any configured time-offset correction)."""
        if self.sim.world_t is None or t > self.sim.world_t + 1e-9:
            dt = 0.5 if self.sim.world_t is None else max(t - self.sim.world_t, 1e-3)
            self.sim.advance(t, dt)
        key = (round(t, 6), cam)
        if self._cache is None or self._cache[0] != key:
            self._cache = (key, self.sim.render(cam, t))
        return self._cache[1]


CALIB_ROOM_PTS = [(1.0, 1.5), (9.0, 1.5), (1.0, 8.5), (9.0, 8.5), (5.0, 5.0), (3.0, 7.0)]


def noisy_homography(h_room_to_img: np.ndarray, noise_px: float, rng, n_pts: int = 4) -> np.ndarray:
    """Image -> room homography estimated like a real calibration: click n floor points
    in the image (with pixel error noise_px) and solve the DLT."""
    from .research.fusion import homography_from_points
    room = CALIB_ROOM_PTS[:n_pts]
    img = []
    for x, d in room:
        u, v, _ = project(h_room_to_img, x, d)
        img.append((u + rng.normal(0, noise_px), v + rng.normal(0, noise_px)))
    return homography_from_points(img, room)


def demo_setup(minutes: float = 45, cameras: int = 1, seed: int = 7, use_schedule: bool = False,
               rows: int = 6, cols: int = 6, occlusion_drop: float = 0.6, calib_noise_px: float = 0.0,
               cam_delay_s=None, cam_jitter_s=None, cam_fov_x=None, time_offset_s=None, calib_points: int = 6,
               schedule=None):
    """Config overrides + simulator for a demo/validation run. Returns (overrides, sim).

    calib_noise_px: pixel error of the clicked calibration points (0 = exact homography).
    cam_delay_s / cam_jitter_s / cam_fov_x: simulated camera latency, jitter and field of view.
    time_offset_s: the per-camera offset correction given to the app (None = no correction).
    """
    kw = {"schedule": [tuple(r) for r in schedule]} if schedule else {}
    sim = SimClassroom(cameras=cameras, seed=seed, rows=rows, cols=cols, occlusion_drop=occlusion_drop,
                       cam_delay_s=cam_delay_s, cam_jitter_s=cam_jitter_s, cam_fov_x=cam_fov_x, **kw)
    crng = np.random.default_rng(seed + 1000)
    cams = []
    for i, h in enumerate(sim.H):
        hom = np.linalg.inv(h) if not calib_noise_px else noisy_homography(h, calib_noise_px, crng, calib_points)
        cam = {"input": f"simulated-camera-{i}", "role": "front" if i == 0 else "aux",
               "homography": (hom / hom[2, 2]).tolist()}  # image -> room
        if time_offset_s is not None:
            cam["time_offset_s"] = float(time_offset_s[i])
        cams.append(cam)
    over = {
        "model": {"backend": "synthetic"},
        "source": {"label": f"DEMO - simulated class, {cameras} camera(s) (not real data)", "process_fps": 2},
        "cameras": cams,
        "room": {"fusion_radius_m": 0.45, "front_until_m": 4.0, "middle_until_m": 7.0,
                 "calibration_pixel_sigma": max(float(calib_noise_px), 2.0),
                 "width_m": sim.width_m, "depth_m": sim.depth_m},
        "teacher": {"region": [0.0, 0.76, 1.0, 1.0], "camera": 0,
                    "events": [[t, k] for t, k in sim.events]},
        "privacy": {"expected_students": len(sim.students)},
    }
    if use_schedule:
        over["context"] = {"schedule": [list(r) for r in sim.schedule]}
    return over, sim


def random_schedule(minutes: float, seed: int):
    """A random lesson plan: segments of 3-10 minutes with random activities (no fixed order),
    so phase models cannot exploit a single fixed timetable."""
    rng = np.random.default_rng(seed)
    phases = ["lecture", "individual_work", "discussion", "qa"]
    out, t, prev = [], 0.0, None
    while t < minutes * 60:
        p = rng.choice([q for q in phases if q != prev] if prev else phases, p=None)
        d = float(rng.uniform(3, 10)) * 60
        if rng.random() < 0.15 and out:
            out.append((t, t + 60.0, "transition"))
            t += 60.0
        out.append((t, min(t + d, minutes * 60), str(p)))
        t += d
        prev = p
    return out
