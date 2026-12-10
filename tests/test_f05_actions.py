"""F5 temporal skeleton action recognition."""

import math

from ceapp.research.actions import classify_window

from helpers import CFG, person


def window(fn, seconds=3.0, fps=5):
    return [(i / fps, fn(i / fps)) for i in range(int(seconds * fps) + 1)]


def test_hand_raise_needs_duration():
    held = classify_window(window(lambda t: person(hand=True)), CFG)
    brief = classify_window(window(lambda t: person(hand=t > 2.6)), CFG)
    assert held["hand_raise"] and not brief["hand_raise"]


def test_stretch_is_not_a_hand_raise():
    r = classify_window(window(lambda t: person(both_hands=True)), CFG)
    assert r["stretch"] and not r["hand_raise"]


def test_stand_up():
    r = classify_window(window(lambda t: person(y=400 - (120 if t > 1.5 else 0))), CFG)
    assert r["stand_up"]


def test_writing_vs_still_head_down():
    def writing(t):
        p = person(pitch=0.1)
        p.keypoints[10] = p.keypoints[10] + [12 * math.sin(2 * math.pi * 0.8 * t), 0]
        return p
    assert classify_window(window(writing), CFG)["writing"]
    assert not classify_window(window(lambda t: person(pitch=0.1)), CFG)["writing"]   # no wrist motion
    assert not classify_window(window(lambda t: person(pitch=0.8)), CFG)["writing"]   # head up


def test_turn_to_peer_needs_to_be_sustained():
    sustained = classify_window(window(lambda t: person(yaw=0.45)), CFG)
    glance = classify_window(window(lambda t: person(yaw=0.45 if t > 2.5 else 0.0)), CFG)
    assert sustained["turn_to_peer"] and not glance["turn_to_peer"]
