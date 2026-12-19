"""Issue 10: the real-video evaluator runs end to end (on a SIMULATED session, flagged as such)."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import validate_research_features as V
from evaluate_real_video import count_prf

ROOT = Path(__file__).resolve().parents[1]


def test_count_prf():
    r = count_prf([2, 0, 1], [1, 1, 1])
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 1)


def test_evaluator_end_to_end_and_flags_simulation(tmp_path):
    con, sid, sim = V.sim_session(6, seed=4)
    db = con.execute("PRAGMA database_list").fetchone()[2]
    rng = np.random.default_rng(0)
    snaps = []
    for k in range(2):
        f = tmp_path / f"s{k}.csv"
        lines = ["t_s,n_visible,n_head_raised,n_head_lowered,n_facing_front,n_arm_raised"]
        for t in range(0, 360, 30):
            up = int(rng.integers(20, 30))
            lines.append(f"{t},36,{up},{36 - up},{up - 2},0")
        f.write_text("\n".join(lines) + "\n")
        snaps.append(str(f))
    evf = tmp_path / "e.csv"
    evf.write_text("t_s,action\n30,hand_raise\n95,hand_raise\n")
    out = tmp_path / "r.json"
    r = subprocess.run([sys.executable, str(ROOT / "evaluate_real_video.py"), "--session", str(sid), "--db", db,
                        "--snapshots", *snaps, "--events", str(evf), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rep = json.loads(out.read_text())
    assert "WARNING" in rep and "simulated" in rep["WARNING"]
    assert rep["shares"]["head_up_pct"]["n"] >= 3
    assert "observer_icc21" in rep["shares"]["head_up_pct"]
    assert "hand_raise" in rep["actions"] and rep["speed"]["fps_median"] is not None
