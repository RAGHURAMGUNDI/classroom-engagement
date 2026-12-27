"""Review R1-01 / R1-07: no indicator from fewer than k MEASURED students; estimand of value and
interval aligned; behaviour under intermittent occlusion and low-confidence keypoints."""

import numpy as np

from ceapp.aggregate import MinuteAggregator
from ceapp.config import load_config

K = 5


def _state(i, zone="front", head=None, move=None, up=None):
    return {"tid": i, "zone": zone, "excluded": False, "p_head_up": head, "p_facing": head,
            "p_looking_down": None if head is None else 1 - head, "upright": up, "movement": move,
            "hand_onset": 0, "conf": 0.8, "missing": 0.1, "head_changed": False}


def _minute(frames):
    agg = MinuteAggregator(load_config())
    for t, states in enumerate(frames):
        agg.add_frame(float(t), states, 10.0)
    return agg.flush()


def test_many_visible_but_few_measured_is_suppressed():
    # 12 visible students, but only 2 have a readable head in every frame
    frames = [[_state(i, head=0.9 if i < 2 else None, move=0.05) for i in range(12)] for _ in range(60)]
    out = _minute(frames)["class"]
    assert out["insufficient"] == 0                      # enough people present
    assert out["head_up_pct"] is None and out.get("head_up_ci_low") is None
    assert out["facing_front_pct"] is None
    assert out["movement"] is not None                   # movement measured for all 12
    assert out["min_indicator_n"] >= K


def test_zone_with_few_measured_is_suppressed():
    frames = [[_state(i, "front", head=0.8) for i in range(10)] +
              [_state(100 + i, "back", head=0.5 if i < 3 else None) for i in range(8)] for _ in range(60)]
    zones = _minute(frames)["zones"]
    assert zones["front"]["head_up_pct"] is not None and zones["front"]["min_indicator_n"] >= K
    assert zones["back"]["head_up_pct"] is None


def test_intermittent_occlusion_uses_only_valid_frames_and_aligns_estimand():
    rng = np.random.default_rng(0)
    frames = []
    for t in range(120):
        n_valid = 8 if t % 2 == 0 else 3                 # every other frame only 3 readable heads
        frames.append([_state(i, head=float(rng.random() < 0.7) if i < n_valid else None) for i in range(10)])
    out = _minute(frames)["class"]
    assert out["head_up_pct"] is not None                # half the frames are valid
    lo, hi, pct = out["head_up_ci_low"], out["head_up_ci_high"], out["head_up_pct"]
    assert lo <= pct <= hi
    # point estimate = ratio over the valid frames only (frames with 3 readable heads ignored)
    vals = [s["p_head_up"] for t, fr in enumerate(frames) if t % 2 == 0 for s in fr if s["p_head_up"] is not None]
    assert abs(pct - 100 * np.mean(vals)) < 0.15


def test_mostly_occluded_minute_is_not_published():
    frames = [[_state(i, head=0.9 if (i < 6 and t % 4 == 0) else None) for i in range(10)] for t in range(60)]
    assert _minute(frames)["class"]["head_up_pct"] is None   # valid in only 25% of frames


def test_low_confidence_keypoints_do_not_count_as_measurements():
    """features.person_features returns None for indicators whose keypoints are below the
    confidence threshold; the aggregate then treats them as unmeasured, not as 'head down'."""
    from ceapp.features import person_features
    cfg = load_config()
    k = np.zeros((17, 2))
    k[0] = (100, 80); k[5] = (120, 120); k[6] = (80, 120)
    s = np.full(17, 0.9)
    s[0] = 0.05                                          # nose barely detected
    p = person_features(k, s, cfg, 0, (720, 1280))
    assert p is None or p.pitch is None
