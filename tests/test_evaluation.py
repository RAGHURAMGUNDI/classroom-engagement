"""Evaluation statistics checked against published worked examples."""

import numpy as np
import pytest

from ceapp import evaluation as ev


def test_icc_shrout_fleiss_example():
    # Shrout & Fleiss (1979), Table 2: ICC(2,1) = 0.29
    r = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]])
    assert ev.icc_2_1(r) == pytest.approx(0.29, abs=0.005)


def test_krippendorff_nominal_example():
    # Krippendorff (2011) "Computing Krippendorff's alpha-reliability", 4 coders x 12 units: alpha = 0.743
    A = [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None]
    B = [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3]
    C = [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None]
    D = [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None]
    units = [list(u) for u in zip(A, B, C, D)]
    assert ev.krippendorff_alpha(units, "nominal") == pytest.approx(0.743, abs=0.001)


def test_kappa_perfect_and_chance():
    a = ["x", "y", "x", "y"] * 10
    assert ev.cohen_kappa(a, a) == pytest.approx(1.0)
    rng = np.random.default_rng(0)
    r1, r2 = rng.choice(["x", "y"], 4000), rng.choice(["x", "y"], 4000)
    assert abs(ev.cohen_kappa(r1, r2)) < 0.05


def test_kappa_matches_sklearn_if_available():
    sk = pytest.importorskip("sklearn.metrics")
    rng = np.random.default_rng(1)
    a = rng.choice(list("abc"), 300)
    b = np.where(rng.random(300) < 0.7, a, rng.choice(list("abc"), 300))
    assert ev.cohen_kappa(a, b) == pytest.approx(sk.cohen_kappa_score(a, b), abs=1e-9)


def test_event_matching_one_to_one():
    m = ev.match_events([10, 20, 30], [10.5, 11, 29, 50], tol_s=2)
    assert (m["tp"], m["fp"], m["fn"]) == (2, 2, 1)
    assert m["precision"] == 0.5 and m["recall"] == pytest.approx(2 / 3)


def test_report_and_agreement():
    rep = ev.classification_report(["a", "a", "b", "b"], ["a", "b", "b", "b"])
    assert rep["accuracy"] == 0.75 and rep["per_class"]["a"]["recall"] == 0.5
    ag = ev.agreement([1, 2, 3, 4, 5], [1.5, 2.5, 3.5, 4.5, 5.5])
    assert ag["bias"] == pytest.approx(0.5) and ag["mae"] == pytest.approx(0.5)


def test_cluster_bootstrap_wider_than_naive_for_correlated_data():
    rng = np.random.default_rng(2)
    sessions = [list(rng.normal(rng.normal(0, 1), 0.1, 30)) for _ in range(8)]
    stat = lambda cl: float(np.mean([x for c in cl for x in c]))
    est, lo, hi = ev.cluster_bootstrap(sessions, stat, n_boot=500)
    flat = [x for c in sessions for x in c]
    naive = 1.96 * np.std(flat) / np.sqrt(len(flat))
    assert (hi - lo) / 2 > 2 * naive
