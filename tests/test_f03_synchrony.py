"""F3 collective behaviour synchronisation."""

import numpy as np

from ceapp.research.synchrony import SynchronyCollector, best_lag, collective_transitions, variance_ratio

from helpers import CFG


def test_variance_ratio_extremes():
    rng = np.random.default_rng(0)
    base = np.sin(np.linspace(0, 6, 60))
    together = np.vstack([base + rng.normal(0, 0.01, 60) for _ in range(20)])
    independent = rng.normal(0, 1, (20, 60))
    assert variance_ratio(together) > 0.9
    assert variance_ratio(independent) < 0.15


def test_collective_transitions_found():
    t = list(np.arange(0, 60, 0.5))
    s = [0.3 if x < 30 else 0.8 for x in t]
    ev = collective_transitions(t, s, window_s=6, delta=0.2)
    assert len(ev) == 1 and 29 <= ev[0][0] <= 31 and ev[0][1] > 0


def test_lag_recovered():
    t = np.arange(0, 120, 0.5)
    front = np.sin(t / 5)
    back = np.sin((t - 3) / 5)       # back reacts 3 s later
    assert abs(best_lag(front, back, 0.5, 10) - 3.0) <= 0.5


def test_collector_uses_temporary_ids_only_within_minute():
    sc = SynchronyCollector(CFG)
    for k in range(60):
        val = 1.0 if (k // 10) % 2 == 0 else 0.0
        sc.add_frame(k, [{"tid": i, "p_head_up": val, "movement": 0.1 * val, "zone": "front"} for i in range(8)])
    out = sc.flush()
    assert out["sync_head_q"] > 0.9
    assert not sc.head and not sc.times   # cleared after the minute
