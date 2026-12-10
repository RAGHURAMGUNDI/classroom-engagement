"""F8 accessibility-aware and uncertainty-aware predictions."""

import numpy as np

from ceapp.research.uncertainty import (ShareWithUncertainty, in_regions, person_probabilities,
                                        personal_head_threshold, soft_probability, wilson_interval)

from helpers import CFG, person


def test_low_confidence_pulls_probability_to_half():
    assert soft_probability(0.9, 0.45, 0.15, confidence=1.0) > 0.95
    assert abs(soft_probability(0.9, 0.45, 0.15, confidence=0.0) - 0.5) < 1e-9
    assert soft_probability(0.46, 0.45, 0.15, confidence=1.0) < 0.6   # borderline stays uncertain


def test_wilson_interval_coverage():
    rng = np.random.default_rng(0)
    p_true, n, hits = 0.7, 30, 0
    for _ in range(2000):
        lo, hi = wilson_interval(rng.binomial(n, p_true) / n, n)
        hits += lo <= p_true <= hi
    assert 0.92 <= hits / 2000 <= 0.98


def test_minute_flagged_uncertain_when_too_few_people():
    s = ShareWithUncertainty()
    for _ in range(60):
        s.add_frame([1.0, 0.0, 1.0])
    r = s.result(min_group=5, max_ci_width_pct=40)
    assert r["uncertain"] == 1


def test_missing_arm_is_unknown_not_down():
    p = person(no_left_arm=True)                       # right arm still visible
    assert p.hand_raised is False
    q = person(no_left_arm=True)
    q.visible[[8, 10]] = False                          # no arm measurable at all
    from ceapp.features import person_features
    k, s = q.keypoints, q.scores.copy()
    s[[7, 8, 9, 10]] = 0.05
    assert person_features(k, s, CFG).hand_raised is None


def test_personal_reference_for_habitually_low_head():
    obs = list(np.random.default_rng(1).normal(0.32, 0.03, 50))    # this person's "looking up" is ~0.32
    thr = personal_head_threshold(obs, 0.45, CFG)
    assert thr < 0.32 and thr >= CFG["accessibility"]["personal_floor"]
    assert personal_head_threshold(obs[:5], 0.45, CFG) == 0.45     # not enough observations yet
    p = person(pitch=0.32)
    assert person_probabilities(p, CFG, thr)["head_up"] > 0.5      # not labelled as looking down
    assert person_probabilities(p, CFG, 0.45)["head_up"] < 0.5


def test_excluded_region():
    p = person(x=100, y=650)                                       # bottom-left corner
    assert in_regions(p, [[0.0, 0.8, 0.2, 1.0]])
    assert not in_regions(p, [[0.5, 0.0, 1.0, 0.5]])
    assert not in_regions(p, [[1, 0.0, 0.8, 0.2, 1.0]])            # region for another camera
