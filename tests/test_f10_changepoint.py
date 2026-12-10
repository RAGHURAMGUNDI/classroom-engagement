"""F10 statistical behaviour change-point detection."""

import numpy as np

from ceapp.research.changepoint import Cusum, detect_changes, pelt


def test_single_step_found_at_right_place():
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(0.75, 0.04, 60), rng.normal(0.45, 0.04, 60)])
    ch = detect_changes(list(range(120)), list(x))
    assert len(ch) == 1 and abs(ch[0]["t_s"] - 60) <= 2 and ch[0]["delta"] < -0.25


def test_multiple_steps():
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(m, 0.03, 40) for m in (0.7, 0.4, 0.8)])
    cps = [c["t_s"] for c in detect_changes(list(range(120)), list(x))]
    assert len(cps) == 2 and abs(cps[0] - 40) <= 2 and abs(cps[1] - 80) <= 2


def test_few_false_alarms_on_autocorrelated_noise():
    rng = np.random.default_rng(2)
    false = 0
    for _ in range(50):
        e = np.zeros(270)                          # 45 minutes of 10 s bins
        for i in range(1, 270):
            e[i] = 0.6 * e[i - 1] + rng.normal(0, 0.03)
        false += len(detect_changes(list(range(270)), list(0.7 + e), min_delta=0.08))
    assert false / 50 <= 0.2                       # on average fewer than 1 false change per 5 lectures


def test_pelt_no_change_on_constant():
    assert pelt(np.ones(50), penalty=1.0) == []


def test_cusum_alarm_on_shift():
    c = Cusum(k=0.5, h=5)
    rng = np.random.default_rng(3)
    alarms = [c.update(v) for v in rng.normal(70, 2, 10)]
    alarms += [c.update(v) for v in rng.normal(55, 2, 5)]
    assert -1 in alarms and 1 not in alarms
