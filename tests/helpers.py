"""Shared test helpers: hand-made skeletons and person features."""

import numpy as np

from ceapp.config import load_config
from ceapp.features import person_features

CFG = load_config()


def skeleton(x=300.0, y=300.0, sw=100.0, pitch=0.75, yaw=0.0, hand=False, both_hands=False, hips=True,
             far_ear_hidden=False, no_left_arm=False, conf=0.9):
    k = np.zeros((17, 2))
    k[5], k[6] = (x + sw / 2, y), (x - sw / 2, y)
    nose_y = y - pitch * sw
    nx = x + yaw * sw
    k[0] = (nx, nose_y)
    k[1], k[2] = (nx + 0.12 * sw, nose_y - 0.08 * sw), (nx - 0.12 * sw, nose_y - 0.08 * sw)
    k[3], k[4] = (x + 0.33 * sw, nose_y), (x - 0.33 * sw, nose_y)
    k[7], k[8] = (x + 0.6 * sw, y + 0.6 * sw), (x - 0.6 * sw, y + 0.6 * sw)
    k[9], k[10] = (x + 0.35 * sw, y + 0.9 * sw), (x - 0.35 * sw, y + 0.9 * sw)
    if hand or both_hands:
        k[8], k[10] = (x - 0.6 * sw, y - 0.5 * sw), (x - 0.6 * sw, y - 1.4 * sw)
    if both_hands:
        k[7], k[9] = (x + 0.6 * sw, y - 0.5 * sw), (x + 0.6 * sw, y - 1.4 * sw)
    k[11], k[12] = (x + 0.4 * sw, y + 1.5 * sw), (x - 0.4 * sw, y + 1.5 * sw)
    k[13:] = (x, y + 2.5 * sw)
    s = np.full(17, conf)
    s[13:] = 0.1
    if not hips:
        s[11:13] = 0.1
    if far_ear_hidden:
        s[4] = 0.1
    if no_left_arm:
        s[[7, 9]] = 0.05
    return k, s


def person(cam=0, hw=(720, 1280), cfg=None, **kw):
    k, s = skeleton(**kw)
    return person_features(k, s, cfg or CFG, cam=cam, frame_hw=hw)
