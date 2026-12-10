"""F7 spatial participation inequality."""

from ceapp.config import merge
from ceapp.research.spatial import SpatialCollector, gini, gradient

from helpers import CFG


def test_gini_bounds():
    assert gini([5, 5, 5, 5]) == 0.0
    assert abs(gini([0, 0, 0, 10]) - 0.75) < 1e-9
    assert gini([1]) is None


def test_gradient_sign():
    assert gradient([0, 1, 2], [80, 70, 60]) < 0


def _states(row_up):
    """row_up: head-up probability per image row band (front, middle, back), 12 people each."""
    states = []
    for r, up in enumerate(row_up):
        y = 0.9 - 0.3 * r
        for i in range(12):
            states.append({"x_norm": (i + 0.5) / 12, "y_norm": y, "p_head_up": up, "movement": 0.1,
                           "hand_onset": int(r == 0 and i == 0)})
    return states


def test_window_summary_and_small_cells_hidden():
    cfg = merge(CFG, {"spatial": {"rows": 3, "cols": 2, "window_minutes": 1}})
    # the frame after the window ends returns the finished window
    sc2 = SpatialCollector(cfg)
    for k in range(60):
        sc2.add_frame(k, _states([0.9, 0.7, 0.4]))
    done = sc2.add_frame(61, [])
    assert done["n_cells"] == 6
    assert done["front_back_gradient"] < 0 and done["gini_head_up"] > 0.05
    # a cell with only 2 people is never reported
    sc3 = SpatialCollector(cfg)
    for k in range(60):
        sc3.add_frame(k, _states([0.9, 0.7, 0.4])[:2])
    assert sc3.flush()["n_cells"] == 0
