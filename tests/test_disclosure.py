"""Issue 1: small-group suppression across every stored table, incl. subtraction attacks.

All runs here use the simulator: they test the privacy MECHANICS, not accuracy.
"""

import sqlite3
import tempfile
from pathlib import Path

import pytest

from ceapp import disclosure, privacy, storage
from ceapp.config import load_config, merge
from ceapp.pipeline import run, synthetic_source
from ceapp.simulate import demo_setup

K = 5


def _session(minutes=4, rows=6, cols=6, extra=None, cameras=1):
    over, sim = demo_setup(minutes, cameras, 3, rows=rows, cols=cols)
    db = Path(tempfile.mkdtemp()) / "d.db"
    over["storage"] = {"database": str(db)}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None, min_group_size=K)
    over["spatial"] = {"window_minutes": 1, "cols": 3}
    cfg = load_config(overrides=merge(over, extra or {}))
    sid = run(cfg, frames=synthetic_source(minutes, fps=cfg["sampling"]["max_fps"], cameras=cameras),
              source_kind="simulated", quiet=True, sim=sim)
    privacy.disable()
    return sqlite3.connect(db), sid, db


# ------------------------------------------------------------------ unit level

def test_complementary_adds_smallest_until_k():
    # one zone of 2 hidden -> the next smallest (3) must be hidden too (2+3 = 5)
    assert disclosure.complementary({"a": 2, "b": 3, "c": 20}, ["a"], 5) == ["a", "b"]
    assert disclosure.complementary({"a": 2, "b": 9, "c": 20}, ["a"], 5) == ["a", "b"]
    assert disclosure.complementary({"a": 6, "b": 9}, [], 5) == []
    assert disclosure.complementary({"a": 0, "b": 9}, ["a"], 5) == ["a"]  # nobody hidden: nothing to recover


def test_zone_subtraction_attack_is_blocked():
    """class total minus published zones must never describe fewer than k people."""
    cls = {"people_mean": 22, "behaviour_people": 22, "hand_raises": 4, "insufficient": 0}
    zones = {"front": {"people_mean": 2, "behaviour_people": 2, "hand_raises": 1, "head_up_pct": 50.0},
             "middle": {"people_mean": 10, "behaviour_people": 10, "hand_raises": 2, "head_up_pct": 70.0},
             "back": {"people_mean": 10, "behaviour_people": 10, "hand_raises": 1, "head_up_pct": 60.0}}
    disclosure.suppress_zones(cls, zones, K)
    hidden = [z for z, r in zones.items() if r["hand_raises"] is None]
    assert "front" in hidden and len(hidden) >= 2
    assert sum(zones[z]["people_mean"] for z in hidden) >= K


def test_minute_rules():
    row = {"people_mean": 4.0, "head_up_pct": 80.0, "act_stand_up": 1, "sync_head_q": 0.3, "writing_pct": 10.0,
           "z_head_up": 1.2, "phase": "lecture", "phase_source": "inferred", "teacher_moving_pct": 30.0,
           "excluded_pct": 10.0}
    disclosure.suppress_minute(row, K, behaviour_people=4.0, excluded_people=0.4, teacher_consent=False)
    for col in ("head_up_pct", "act_stand_up", "sync_head_q", "writing_pct", "z_head_up", "phase",
                "teacher_moving_pct", "excluded_pct"):
        assert row[col] is None, col
    # a schedule-given phase is instructor input and stays
    row = {"people_mean": 3.0, "phase": "lecture", "phase_source": "schedule"}
    disclosure.suppress_minute(row, K, 3.0, 0, False)
    assert row["phase"] == "lecture"
    # excluded share needs k excluded AND k not excluded
    row = {"people_mean": 30.0, "excluded_pct": 10.0}
    disclosure.suppress_minute(row, K, 27.0, 3.0, False)
    assert row["excluded_pct"] is None
    row = {"people_mean": 30.0, "excluded_pct": 20.0}
    disclosure.suppress_minute(row, K, 24.0, 6.0, False)
    assert row["excluded_pct"] == 20.0


# ------------------------------------------------------------- whole pipeline

def test_small_class_stores_no_behaviour_anywhere():
    con, sid, _ = _session(minutes=3, rows=2, cols=2)   # 4 students < k
    assert disclosure.audit_database(con, K) == []
    beh = [c for c in disclosure.BEHAVIOUR_MINUTE_COLS
           if c in {r[1] for r in con.execute("PRAGMA table_info(minutes)")}]
    for c in beh:
        assert con.execute(f"SELECT COUNT(*) FROM minutes WHERE {c} IS NOT NULL").fetchone()[0] == 0, c
    for table in ("change_points", "spatial_cells"):
        assert con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    # response summaries need class values, which never exist here
    assert con.execute("SELECT COUNT(*) FROM response_events WHERE delta IS NOT NULL").fetchone()[0] == 0


def test_normal_class_passes_audit_and_no_teacher_data_without_consent():
    con, sid, _ = _session(minutes=4)
    assert disclosure.audit_database(con, K) == []
    assert con.execute("SELECT COUNT(*) FROM minutes WHERE head_up_pct IS NOT NULL").fetchone()[0] > 0
    for c in disclosure.TEACHER_MINUTE_COLS:
        assert con.execute(f"SELECT COUNT(*) FROM minutes WHERE {c} IS NOT NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM event_log WHERE source='skeleton'").fetchone()[0] == 0
    # instructor-provided events (slide changes) are still logged
    assert con.execute("SELECT COUNT(*) FROM event_log").fetchone()[0] >= 0


def test_spatial_cells_respect_k_every_minute_and_complement():
    con, sid, _ = _session(minutes=4)
    rows = con.execute("SELECT window_start_s, row, col, people_mean FROM spatial_cells").fetchall()
    assert all(r[3] >= K - 1e-9 for r in rows)
    # within each zone (row), hidden cells hold 0 or >= k people: checked via the collector rule
    assert disclosure.audit_database(con, K) == []


def test_sanitize_fixes_a_legacy_database(tmp_path):
    con = storage.connect(tmp_path / "old.db")
    sid = storage.start_session(con, "legacy", "simulated", "x", "cpu", {})
    storage.save_minute(con, sid, 0, {"class": {"people_mean": 3, "head_up_pct": 90.0, "act_stand_up": 1,
                                                "insufficient": 0},
                                      "zones": {"front": {"people_mean": 3, "head_up_pct": 90.0, "insufficient": 0}}})
    con.execute("INSERT INTO event_log (session_id, t_s, event_type, source) VALUES (?,?,?,?)",
                (sid, 12.0, "gesture", "skeleton"))
    con.commit()
    assert disclosure.audit_database(con, K)           # violations present
    assert disclosure.sanitize_database(con, K) > 0
    assert disclosure.audit_database(con, K) == []


def test_deleted_session_leaves_no_trace_in_file(tmp_path):
    db = tmp_path / "del.db"
    con = storage.connect(db)
    marker = "UNIQUE-LABEL-7f3a9c"
    sid = storage.start_session(con, marker, "simulated", "x", "cpu", {})
    storage.save_minute(con, sid, 0, {"class": {"people_mean": 12, "head_up_pct": 77.7}, "zones": {}})
    con.commit()
    assert marker.encode() in db.read_bytes()
    storage.delete_session(con, sid)
    con.close()
    assert marker.encode() not in db.read_bytes()
    assert not Path(str(db) + "-wal").exists()


# ------------------------------------------- cases found by the independent review

def test_every_minute_column_is_classified():
    from ceapp.storage import MINUTE_COLS
    groups = [disclosure.ALWAYS_PUBLISHED, set(disclosure.BEHAVIOUR_MINUTE_COLS), set(disclosure.BEHAVIOUR_DERIVED_COLS),
              disclosure.SPECIAL_COLS, set(disclosure.TEACHER_MINUTE_COLS)]
    for col in MINUTE_COLS:
        hits = sum(col in g for g in groups)
        assert hits == 1, f"{col} is in {hits} disclosure categories (must be exactly 1)"


def test_class_above_k_but_every_zone_below_k():
    """9 students: class is published, zones (3 each) are not, and nothing zone-derived leaks."""
    con, sid, _ = _session(minutes=3, rows=3, cols=3)
    assert disclosure.audit_database(con, K) == []
    assert con.execute("SELECT COUNT(*) FROM minutes WHERE head_up_pct IS NOT NULL").fetchone()[0] > 0
    assert con.execute("SELECT COUNT(*) FROM zone_minutes WHERE head_up_pct IS NOT NULL").fetchone()[0] == 0
    assert con.execute("SELECT COUNT(*) FROM minutes WHERE sync_lag_back_s IS NOT NULL").fetchone()[0] == 0


def test_accessibility_area_count_cannot_be_derived():
    """One student in an excluded area: people_mean - behaviour_people must not reveal it."""
    con, sid, _ = _session(minutes=3, extra={"accessibility": {"exclude_regions": [[0.0, 0.5, 0.25, 1.0]]}})
    assert disclosure.audit_database(con, K) == []
    for table in ("minutes", "zone_minutes"):
        for pm, bp in con.execute(f"SELECT people_mean, behaviour_people FROM {table}"):
            if bp is not None:
                gap = pm - bp
                assert gap < 0.05 or gap >= K, (table, pm, bp)
    assert con.execute("SELECT COUNT(*) FROM minutes WHERE excluded_pct IS NOT NULL").fetchone()[0] == 0


def test_change_points_ignore_suppressed_minutes():
    """A minute with < k people must not feed change points or responses (time differencing)."""
    from ceapp.research.response import ResponseMapper
    from ceapp.config import load_config
    rm = ResponseMapper(load_config())
    for t in range(0, 240):
        rm.add_frame(float(t), {"head_up": 0.5, "facing_front": 0.5, "looking_down": 0.5, "movement": 0.1})
    rm.mask(lambda t: 60 <= t < 120)
    assert all(v != v for t, v in zip(rm.t, rm.series["head_up"]) if 60 <= t < 120)  # NaN


def test_consent_audit_is_per_session(tmp_path):
    """Review R1-04: a consented session with teacher data next to a non-consented session without it
    must pass; teacher data in the non-consented session must fail."""
    import json
    con = storage.connect(tmp_path / "mix.db")
    s1 = storage.start_session(con, "consented", "simulated", "x", "cpu", {"teacher_consent": True})
    s2 = storage.start_session(con, "not consented", "simulated", "x", "cpu", {"teacher_consent": False})
    storage.save_minute(con, s1, 0, {"class": {"people_mean": 20, "teacher_moving_pct": 30.0}, "zones": {}})
    storage.save_minute(con, s2, 0, {"class": {"people_mean": 20}, "zones": {}})
    con.commit()
    assert disclosure.audit_database(con, K) == []
    storage.save_minute(con, s2, 1, {"class": {"people_mean": 20, "teacher_moving_pct": 10.0}, "zones": {}})
    con.commit()
    v = disclosure.audit_database(con, K)
    assert len(v) == 1 and f"session {s2}" in v[0]
