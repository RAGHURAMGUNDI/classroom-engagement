"""Feature 2: Teaching Strategy Response Analytics (synthetic series and simulated lessons)."""

import math

import numpy as np
import pytest

from ceapp.research import strategy as fst

H = 5.0


def _series(rng, events, rho=0.6, sd=0.04, M=0.12, D=10.0, n=720):
    e = np.zeros(n)
    for i in range(1, n):
        e[i] = rho * e[i - 1] + rng.normal(0, sd * math.sqrt(1 - rho ** 2))
    t = (np.arange(n) + 0.5) * H
    s = 0.6 + e
    for te in events:
        dt = t - te - D
        s = s + np.where((dt >= 0) & (dt < 25), M, 0.0)
    return t, s


def test_known_response_is_recovered():
    rng = np.random.default_rng(0)
    ev = list(np.arange(200, 3400, 260.0))
    t, s = _series(rng, ev)
    an = fst.StrategyAnalyzer({"strategy": {"n_null": 100}})
    r = an.analyse_event_type(t, s, ev, [(0, 3600, "presentation")], "presentation", ev)
    assert r["n_events"] == len(ev)
    assert 5 <= r["latency_s"] <= 15 and r["magnitude"] == pytest.approx(0.12, abs=0.03)
    assert r["recovery_s"] is not None and r["duration_s"] >= 15
    assert r["delta_ci"][0] > 0 and r["matched_p"] < 0.05


def test_no_response_gives_no_finding():
    rng = np.random.default_rng(1)
    ev = list(np.arange(200, 3400, 260.0))
    t, s = _series(rng, ev, M=0.0)
    an = fst.StrategyAnalyzer({"strategy": {"n_null": 100}})
    r = an.analyse_event_type(t, s, ev, [(0, 3600, "presentation")], "presentation", ev)
    assert r["delta_ci"][0] <= 0 <= r["delta_ci"][1]


def test_too_few_events_not_reported():
    rng = np.random.default_rng(2)
    t, s = _series(rng, [500, 1500])
    an = fst.StrategyAnalyzer({"strategy": {}})
    assert an.analyse_event_type(t, s, [500, 1500], [], None, []) is None


def test_overlapping_events_form_clusters():
    assert fst.clusters([0, 50, 100, 500, 900, 950], 120) == [[0, 1, 2], [3], [4, 5]]


def test_delta_interval_uses_t_when_few_clusters():
    d = np.array([1.0, 1.2, 0.8, 1.1, 0.9, 1.0])
    lo, hi = fst.delta_interval(d, [[0, 1], [2, 3], [4, 5]])
    assert lo < 1.0 < hi and hi - lo > 0.1


def test_random_effects_known_values():
    # identical estimates -> no heterogeneity; pooled = common value
    r = fst.random_effects([2.0, 2.0, 2.0], [0.5, 0.5, 0.5])
    assert r["pooled"] == pytest.approx(2.0) and r["tau2"] == pytest.approx(0) and r["I2"] == 0
    r = fst.random_effects([0.0, 4.0, 8.0], [0.5, 0.5, 0.5])
    assert r["tau2"] > 0 and r["I2"] > 0.9 and r["ci"][1] - r["ci"][0] > 4


def test_spearman():
    assert fst.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert fst.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)


def test_polls_below_k_are_rejected(tmp_path):
    p = tmp_path / "polls.csv"
    p.write_text("session_id,item,n_responses,pct_correct\n1,q1,30,70\n1,q2,3,100\n2,q1,25,55\n")
    rows = fst.read_polls(p, 5)
    assert [r["item"] for r in rows] == ["q1", "q1"]


def test_segments_validation_and_inference(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("start_s,end_s,activity\n0,300,board_teaching\n300,600,group_discussion\n")
    segs = fst.read_segments(p)
    assert fst.activity_at(segs, 310) == "group_discussion"
    bad = tmp_path / "b.csv"
    bad.write_text("start_s,end_s,activity\n0,300,daydreaming\n")
    with pytest.raises(ValueError):
        fst.read_segments(bad)
    inf = fst.infer_segments({0: "lecture", 1: "lecture", 2: "qa", 3: "qa", 4: "lecture"}, slide_times=[250])
    assert [a for _, _, a in inf] == ["board_teaching", "questioning", "presentation"]


def test_strategy_needs_teacher_consent_and_respects_privacy(tmp_path):
    import sqlite3
    from ceapp import disclosure, privacy
    from ceapp.config import load_config
    from ceapp.pipeline import run, synthetic_source
    from ceapp.simulate import demo_setup
    for consent in (False, True):
        over, sim = demo_setup(20, 1, 21)
        db = tmp_path / f"s{consent}.db"
        ann = tmp_path / "ann.csv"
        ann.write_text("start_s,end_s,activity\n" + "".join(
            f"{a},{b},{ {'lecture': 'presentation', 'qa': 'questioning', 'discussion': 'group_discussion', 'individual_work': 'independent_problem_solving'}.get(p, 'transition')}\n"
            for a, b, p in sim.schedule if a < 1200))
        over["storage"] = {"database": str(db)}
        over["privacy"] = dict(over["privacy"], retention_days=None)
        over["teacher"] = dict(over["teacher"], consent=consent)
        over["strategy"] = {"annotations_csv": str(ann), "n_null": 50}
        cfg = load_config(overrides=over)
        run(cfg, frames=synthetic_source(20, fps=cfg["sampling"]["max_fps"]), source_kind="simulated", quiet=True,
            sim=sim)
        privacy.disable()
        con = sqlite3.connect(db)
        n = con.execute("SELECT COUNT(*) FROM strategy_responses").fetchone()[0]
        assert disclosure.audit_database(con, 5) == []
        if not consent:
            assert n == 0 and con.execute("SELECT COUNT(*) FROM activity_segments").fetchone()[0] == 0
        else:
            assert n > 0
            # slide changes are followed by a head-raised response in the simulator
            r = con.execute("SELECT delta, magnitude, latency_s, n_events FROM strategy_responses WHERE "
                            "event_type='slide_change' AND indicator='head_up' AND zone='class'").fetchone()
            assert r is not None and r[1] > 5 and r[2] is not None and r[3] >= 3
            assert con.execute("SELECT MIN(n_events) FROM strategy_responses").fetchone()[0] >= 3


def test_report_builds_and_labels_simulation(tmp_path):
    import sqlite3
    from ceapp import privacy
    from ceapp.config import load_config
    from ceapp.pipeline import run, synthetic_source
    from ceapp.report import build_report
    from ceapp.simulate import demo_setup
    over, sim = demo_setup(6, 1, 3)
    db = tmp_path / "r.db"
    over["storage"] = {"database": str(db)}
    over["privacy"] = dict(over["privacy"], retention_days=None)
    over["teacher"] = dict(over["teacher"], consent=True)
    cfg = load_config(overrides=over)
    sid = run(cfg, frames=synthetic_source(6, fps=cfg["sampling"]["max_fps"]), source_kind="simulated", quiet=True,
              sim=sim)
    privacy.disable()
    html = build_report(sqlite3.connect(db), sid, 5)
    assert "SIMULATED DATA" in html and "not</b> evidence" in html and "<svg" in html
    assert "<img" not in html
