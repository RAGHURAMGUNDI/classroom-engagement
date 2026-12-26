"""Summary logic of the no-ground-truth classroom video run (no model, no video)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

import classroom_video as cv  # noqa: E402


def test_clip_stats_stability_and_measurable_share():
    feats = [{"sw": 30, "head_up": True, "facing": True}, {"sw": 30, "head_up": False, "facing": None},
             {"sw": 10, "head_up": True, "facing": True}]          # last one too small to measure
    s = cv.clip_stats([10, 10, 12, 10], feats, [50.0, 70.0])
    assert s["count_median"] == 10 and abs(s["count_abs_change_mean"] - 4 / 3) < 1e-9
    assert abs(s["measurable_share"] - 2 / 3) < 1e-9 and s["head_up_share"] == 0.5
    assert s["facing_front_share"] == 1.0 and s["latency_ms_median"] == 60.0


def test_summary_and_preset_agreement():
    st = lambda n: cv.clip_stats([n, n], [{"sw": 30, "head_up": True, "facing": True}], [1.0])
    clips = {f"c{i}": {"level": lvl, "a": st(n), "b": st(n + 1)}
             for i, (lvl, n) in enumerate([("low", 5), ("high", 9), ("high", 12)])}
    out = cv.summarise(clips, ["a", "b"])
    ag = out["preset_agreement"]["a_vs_b"]
    assert ag["mean_abs_count_diff"] == 1.0 and ag["pearson_r_clip_counts"] == 1.0
    assert out["exploratory_by_engagement_label"]["a"]["high"]["count_mean"]["n_clips"] == 2
