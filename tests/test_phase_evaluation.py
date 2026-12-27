"""Issue 5: phase evaluation uses independent annotations, never the app's own input."""

import json
import subprocess
import sys
from pathlib import Path

import validate_research_features as V
from evaluate_phases import label_minutes, map_copus

ROOT = Path(__file__).resolve().parents[1]


def test_copus_mapping():
    assert map_copus("L Lec") == "lecture"
    assert map_copus("CG L") == "discussion"        # student group work wins over listening
    assert map_copus("Ind MG") == "individual_work"
    assert map_copus("AnQ PQ") == "qa"
    assert map_copus("W Adm") == "transition"


def test_label_minutes_majority_and_coverage():
    rows = [(0, 40, "lecture"), (40, 60, "qa"), (60, 70, "lecture")]
    lab = label_minutes(rows, [0, 1])
    assert lab == {0: "lecture"}          # minute 1 has only 10 s annotated


def _write(path, rows):
    path.write_text("start_s,end_s,mode\n" + "".join(f"{s},{e},{m}\n" for s, e, m in rows))


def test_end_to_end_with_simulated_observers(tmp_path):
    """Simulated observers = the simulator's TRUE schedule with independent boundary errors.
    (Mechanics check only: real evaluation needs real annotators.)"""
    con, sid, sim = V.sim_session(20, seed=11)
    db = con.execute("PRAGMA database_list").fetchone()[2]
    import numpy as np
    rng = np.random.default_rng(0)
    files = []
    for k in range(2):
        rows = [(max(0, s + rng.normal(0, 10)), e + rng.normal(0, 10), p) for s, e, p in sim.schedule]
        f = tmp_path / f"obs{k}.csv"
        _write(f, rows)
        files.append(str(f))
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(ROOT / "evaluate_phases.py"), "--session", str(sid), "--db", db,
                        "--out", str(out)] + files, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert rep["observer_kappa_1v2"] > 0.8 and rep["minutes_scored"] > 10
    assert rep["kappa"] is not None


def test_copied_output_is_refused(tmp_path):
    con, sid, sim = V.sim_session(6, seed=11)
    db = con.execute("PRAGMA database_list").fetchone()[2]
    rows = [(m * 60, m * 60 + 60, p) for m, p in con.execute(
        "SELECT minute, phase FROM minutes WHERE session_id=? AND phase IS NOT NULL", (sid,))]
    f = tmp_path / "copied.csv"
    _write(f, rows)
    r = subprocess.run([sys.executable, str(ROOT / "evaluate_phases.py"), "--session", str(sid), "--db", db, str(f)],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "independently" in (r.stdout + r.stderr)
