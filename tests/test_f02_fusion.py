"""F2 occlusion-aware multi-camera fusion."""

import numpy as np

from ceapp.research.fusion import estimate_occlusion, fuse, homography_from_points, project, to_room
from ceapp.simulate import cam0_h, cam1_h, project as sim_project

from helpers import person


def test_homography_recovers_known_mapping():
    h_true = np.linalg.inv(cam0_h())  # image -> room
    room = [(1, 2), (9, 2), (9, 9), (1, 9), (5, 5)]
    img = [sim_project(cam0_h(), x, d)[:2] for x, d in room]
    h = homography_from_points(img[:4], room[:4])
    assert np.allclose(to_room(h, img[4]), room[4], atol=1e-6)
    assert np.allclose(to_room(h_true, img[4]), room[4], atol=1e-6)


def test_occlusion_marks_person_behind():
    front = person(x=300, y=400, sw=100)   # lower in image = nearer the front camera
    back = person(x=310, y=380, sw=100)    # almost fully behind
    side = person(x=900, y=380, sw=100)
    estimate_occlusion([front, back, side])
    assert back.occlusion > 0.7 and front.occlusion < 0.2 and side.occlusion < 0.2


def _seen(h_room_to_img, x, d, cam):
    u, v, w = sim_project(h_room_to_img, x, d)
    sw = 0.4 * 300 / w
    return person(cam=cam, x=u, y=v - 1.6 * sw, sw=sw)


def test_fusion_counts_each_person_once():
    truth = [(2, 3), (4, 3), (6, 3), (8, 3), (3, 6), (5, 6), (7, 6)]
    hs = [cam0_h(), cam1_h()]
    views = []
    for cam, h in enumerate(hs):
        # each camera misses a different person (occluded)
        people = [_seen(h, x, d, cam) for i, (x, d) in enumerate(truth) if i != cam]
        project(people, np.linalg.inv(h))
        views.append(people)
    fused = fuse(views, radius_m=0.45)
    assert len(fused) == len(truth)                      # nobody double-counted, nobody lost
    assert sum(p.n_views > 1 for p in fused) == len(truth) - 2


def test_fusion_keeps_least_occluded_view():
    a = person(cam=0, x=300, y=300)
    b = person(cam=1, x=600, y=300)
    a.room, b.room = np.array([5.0, 5.0]), np.array([5.1, 5.0])
    a.occlusion, b.occlusion = 0.8, 0.0
    fused = fuse([[a], [b]], 0.45)
    assert len(fused) == 1 and fused[0].cam == 1 and fused[0].n_views == 2


def test_same_camera_people_never_merged():
    a, b = person(cam=0, x=300, y=300), person(cam=0, x=340, y=300)
    a.room, b.room = np.array([5.0, 5.0]), np.array([5.2, 5.0])
    assert len(fuse([[a, b]], 0.45)) == 2
