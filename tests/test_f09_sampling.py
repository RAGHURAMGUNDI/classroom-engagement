"""F9 dynamic resolution and inference sampling."""

import numpy as np

from ceapp.config import merge
from ceapp.research.sampling import AdaptiveSampler, DynamicResolution, nms, tile_grid

from helpers import CFG

CFG9 = merge(CFG, {"source": {"process_fps": 2}, "sampling": {"min_fps": 1, "max_fps": 6, "latency_budget_ms": 400}})


def test_slow_hardware_lowers_rate_within_budget():
    s = AdaptiveSampler(CFG9)
    for _ in range(30):
        s.update(900, 0.5, 0.1)          # 900 ms per frame: cannot keep up at 2 fps
    assert s.fps <= 1.0 + 1e-9


def test_activity_spike_raises_rate_then_relaxes():
    s = AdaptiveSampler(CFG9)
    s.update(20, 0.5, 0.1)
    s.update(20, 0.9, 0.1)               # sudden collective change
    assert s.fps == 6
    for _ in range(30):
        s.update(20, 0.9, 0.1)
    assert abs(s.fps - 2) < 0.01


def test_resolution_shrinks_for_big_people_when_slow_and_tiles_for_small():
    r = DynamicResolution(CFG9)
    for _ in range(3):
        r.update([150] * 20, 800)        # big people, slow
    assert r.scale < 1.0 and not r.tiles
    r2 = DynamicResolution(CFG9)
    r2.update([20] * 20, 50)             # small people, fast
    assert r2.scale == 1.0 and r2.tiles


def test_tiles_cover_frame_and_nms_merges_duplicates():
    tiles = tile_grid(720, 1280, 2, 0.2)
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) == 1280 and max(t[3] for t in tiles) == 720
    boxes = np.array([[100, 100, 200, 300, 0.9],
                      [102, 101, 199, 298, 0.8],   # same person seen in two tiles
                      [150, 100, 200, 300, 0.5],   # partial box at a tile edge, inside the first
                      [600, 100, 700, 300, 0.7]])  # a different person
    assert len(nms(boxes, 0.5)) == 2
