"""F4 teacher-student response mapping."""

import numpy as np

from ceapp.research.response import ResponseMapper, TeacherEventDetector, pick_teacher

from helpers import CFG, person


def _series(mapper, events, effect, rng, seconds=1800):
    for t in np.arange(0, seconds, 0.5):
        v = 0.5 + rng.normal(0, 0.03)
        if any(e + 2 <= t <= e + 20 for e in events):
            v += effect
        mapper.add_frame(float(t), {"head_up": v, "facing_front": 0.8 + rng.normal(0, 0.03),
                                    "looking_down": 1 - v, "movement": 0.1})


def test_real_response_detected():
    rng = np.random.default_rng(1)
    m = ResponseMapper(CFG)
    events = list(range(100, 1700, 150))
    _series(m, events, 0.2, rng)
    for e in events:
        m.add_event(e, "slide_change")
    r = {x["indicator"]: x for x in m.summarise()}["head_up"]
    assert 15 <= r["delta"] <= 25 and r["p_value"] < 0.05 and r["ci_low"] > 0


def test_no_response_not_reported_as_significant():
    rng = np.random.default_rng(2)
    m = ResponseMapper(CFG)
    events = list(range(100, 1700, 150))
    _series(m, events, 0.0, rng)
    for e in events:
        m.add_event(e, "teacher_gesture")
    r = {x["indicator"]: x for x in m.summarise()}["head_up"]
    assert r["p_value"] > 0.05


def test_teacher_events_from_skeleton():
    det = TeacherEventDetector(CFG)
    events = []
    for k in range(20):
        t = k * 0.25
        x = 300 + (0 if t < 2 else 200 * (t - 2))   # starts walking at t=2
        events += det.update(t, person(x=x, y=500, hand=(1 <= t <= 2)))
    assert "teacher_gesture" in events and "teacher_walk_start" in events


def test_teacher_picked_by_region_only():
    student = person(x=640, y=300)
    teacher = person(x=640, y=650, sw=120)
    assert pick_teacher([student, teacher], [0, 0.76, 1, 1], 0) is teacher
    assert pick_teacher([student, teacher], None, 0) is None
