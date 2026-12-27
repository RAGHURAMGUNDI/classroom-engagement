"""F6 adaptive classroom baseline."""

import sqlite3

import numpy as np

from ceapp.config import merge
from ceapp.research.baseline import AdaptiveThresholds, EWMABaseline, otsu_threshold, read_profile, update_profile

from helpers import CFG


def test_otsu_finds_valley_between_up_and_down():
    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(0.1, 0.05, 400), rng.normal(0.6, 0.06, 600)])
    thr = otsu_threshold(vals)
    assert 0.25 <= thr <= 0.45


def test_thresholds_adapt_per_zone_after_calibration():
    cfg = merge(CFG, {"baseline": {"calibration_minutes": 1}})
    at = AdaptiveThresholds(cfg)
    rng = np.random.default_rng(1)
    for i in range(600):
        t = i * 0.1
        at.observe(t, "back", float(rng.choice([rng.normal(0.05, 0.03), rng.normal(0.35, 0.04)])))
        at.observe(t, "front", float(rng.choice([rng.normal(0.15, 0.04), rng.normal(0.8, 0.05)])))
    at.observe(61, "front", 0.5)
    assert at.calibrated and at.get("back") < at.get("front")
    assert at.samples == {"front": [], "middle": [], "back": []}   # raw samples discarded


def test_ewma_flags_shift():
    b = EWMABaseline(alpha=0.2)
    zs = [b.update(70 + n) for n in np.random.default_rng(2).normal(0, 2, 15)]
    z_shift = b.update(40)
    assert all(z is None or abs(z) < 3.5 for z in zs) and z_shift < -4


def test_course_profile_running_mean():
    con = sqlite3.connect(":memory:")
    update_profile(con, "EE101", {"head_up_pct": [60, 70]})
    update_profile(con, "EE101", {"head_up_pct": [80]})
    mean, sd, n = read_profile(con, "EE101")["head_up_pct"]
    assert n == 3 and abs(mean - 70) < 1e-9 and abs(sd - 10) < 1e-9


def test_profile_contribution_deleted_with_session(tmp_path):
    from ceapp import storage
    con = storage.connect(tmp_path / "p.db")
    s1 = storage.start_session(con, "a", "simulated", "x", "cpu", {})
    s2 = storage.start_session(con, "b", "simulated", "x", "cpu", {})
    update_profile(con, "EE101", {"head_up_pct": [60, 70]}, s1)
    update_profile(con, "EE101", {"head_up_pct": [80, 90]}, s2)
    assert read_profile(con, "EE101")["head_up_pct"][2] == 4
    storage.delete_session(con, s2)
    mean, sd, n = read_profile(con, "EE101")["head_up_pct"]
    assert n == 2 and abs(mean - 65) < 1e-9
