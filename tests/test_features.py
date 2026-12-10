"""Check each posture rule on hand-made skeletons."""

import numpy as np

from ceapp.config import load_config
from ceapp.features import person_features

CFG = load_config()


def skeleton(head_up=True, turned=False, hand=False, hips=True):
    """A seated person facing the camera, shoulders at y=300, width 100 px."""
    k = np.zeros((17, 2))
    k[5], k[6] = (350, 300), (250, 300)
    nose_y = 225 if head_up else 290
    nose_x = 300 + (35 if turned else 0)
    k[0] = (nose_x, nose_y)
    k[1], k[2] = (nose_x + 12, nose_y - 8), (nose_x - 12, nose_y - 8)
    k[3], k[4] = (333, nose_y), (267, nose_y)
    k[7], k[8] = (360, 360), (240, 360)
    k[9], k[10] = (335, 390), (265, 390)
    if hand:
        k[8], k[10] = (240, 250), (240, 160)
    k[11], k[12] = (340, 450), (260, 450)
    s = np.full(17, 0.9)
    s[13:] = 0.1
    if not hips:
        s[11:13] = 0.1
    if turned:
        s[4] = 0.1  # far ear hidden
    return k, s


def test_facing_front_head_up():
    p = person_features(*skeleton(), CFG)
    assert p.facing_front is True and p.head_up is True and p.upright is True and p.hand_raised is False


def test_looking_down():
    p = person_features(*skeleton(head_up=False), CFG)
    assert p.head_up is False


def test_turned_away():
    p = person_features(*skeleton(turned=True), CFG)
    assert p.facing_front is False


def test_hand_raised():
    p = person_features(*skeleton(hand=True), CFG)
    assert p.hand_raised is True


def test_hips_hidden_means_upright_unknown():
    p = person_features(*skeleton(hips=False), CFG)
    assert p.upright is None


def test_missing_shoulder_skips_person():
    k, s = skeleton()
    s[5] = 0.1
    assert person_features(k, s, CFG) is None
