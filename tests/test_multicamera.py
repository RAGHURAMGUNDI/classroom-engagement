"""Issue 4: multi-camera alignment, calibration, fusion and double counting (simulator)."""

import numpy as np

from ceapp.config import load_config
from ceapp.features import person_features
from ceapp.research import fusion as f02
from ceapp.simulate import SimClassroom, cam0_h, noisy_homography, project

from helpers import person


def _p(cam, x, d, cov=0.01):
    q = person(cam=cam)
    q.room, q.room_cov = np.array([x, d], float), cov * np.eye(2)
    return q


def test_fusion_is_one_to_one():
    """Two side-camera views near one front-camera view: only one may merge with it."""
    a = _p(0, 5.0, 5.0)
    b1, b2 = _p(1, 5.05, 5.0), _p(1, 5.2, 5.0)
    out = f02.fuse([[a], [b1, b2]], 0.45)
    assert len(out) == 2
    assert sum(p.n_views == 2 for p in out) == 1


def test_uncertain_far_positions_still_merge():
    """Far from the camera the position is uncertain: a 0.8 m gap is the same person."""
    a, b = _p(0, 5.0, 9.0, cov=0.2), _p(1, 5.8, 9.0, cov=0.05)
    assert len(f02.fuse([[a], [b]], 0.45)) == 1
    c, d = _p(0, 5.0, 2.0, cov=0.005), _p(1, 5.8, 2.0, cov=0.005)   # near: clearly two people
    assert len(f02.fuse([[c], [d]], 0.45)) == 2


def test_jacobian_matches_finite_difference():
    h = np.linalg.inv(cam0_h())
    pt = np.array([640.0, 400.0])
    J = f02.homography_jacobian(h, pt)
    eps = 1e-3
    num = np.column_stack([(f02.to_room(h, pt + [eps, 0]) - f02.to_room(h, pt - [eps, 0])) / (2 * eps),
                           (f02.to_room(h, pt + [0, eps]) - f02.to_room(h, pt - [0, eps])) / (2 * eps)])
    assert np.allclose(J, num, atol=1e-6)


def test_calibration_report_detects_bad_points():
    h = cam0_h()
    room = [(1, 1.5), (9, 1.5), (1, 8.5), (9, 8.5), (5, 5), (3, 7)]
    img = [project(h, x, d)[:2] for x, d in room]
    good = f02.calibration_report(img, room)
    assert good["loo_rmse_m"] < 1e-6
    bad_img = list(img)
    bad_img[2] = (bad_img[2][0] + 25, bad_img[2][1])
    assert f02.calibration_report(bad_img, room)["loo_rmse_m"] > 0.2
    assert f02.calibration_report(img[:4], room[:4])["loo_rmse_m"] is None   # 4 points: cannot tell


def test_delayed_camera_shows_older_world():
    sim = SimClassroom(cameras=2, seed=1, cam_delay_s=[0.0, 2.0])
    for i in range(20):
        sim.advance(i * 0.5, 0.5)
    snap_now = sim._snapshot(9.5)[0]
    snap_delayed = sim._snapshot(9.5 - 2.0)[0]
    assert snap_now == 9.5 and snap_delayed == 7.5


def test_offset_estimated_on_simulator():
    cfg = load_config()
    sim = SimClassroom(cameras=2, seed=5, cam_delay_s=[0.0, 1.5])
    per = [[], []]
    t, dt = 0.0, 0.25
    while t < 300:
        sim.advance(t, dt)
        for ci in range(2):
            k, s = sim.render(ci, t)
            per[ci].append([person_features(k[j], s[j], cfg, cam=ci) for j in range(len(k))])
        t += dt
    off, r, ratio = f02.estimate_time_offset(f02.sync_signal(per[0]), f02.sync_signal(per[1]), dt, 4.0)
    assert abs(off - 1.5) <= 0.25 and ratio < 0.6


def test_noisy_calibration_double_counting_bounded():
    """With 5 px calibration error, two cameras must not inflate the head count (was +7 of 36 before)."""
    import validate_multicamera as V
    r = V.run_scenario(2, {"calib_noise_px": 5}, minutes=0.5, seed=3)
    assert abs(r["count_bias"]) < 1.0 and r["duplicates_per_100"] < 1.0
