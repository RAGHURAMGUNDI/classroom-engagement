"""One-page class-test summary: each pass-mark row from the local database (test plan, section 4)."""
import os
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from ceapp import session_summary as ssum
from ceapp import storage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import summarize_session  # noqa: E402

CHECKS_ON = {"audit_connections": True, "block_network": True, "require_offline": False}


def _session(con, minutes=5, cameras=2, delay=0.4, best=None, people=30.0, reason="completed", kind="stream",
             checks=CHECKS_ON, reconnects=0, end=True):
    settings = {"cameras": cameras}
    if checks is not None:
        settings["privacy_checks"] = checks
    sid = storage.start_session(con, "Week 2", kind, "rtmpose-s", "cpu", settings)
    for m in range(minutes):
        c = {"people_mean": people, "behaviour_people": people, "cameras": cameras, "fps": 1.9,
             "camera_dropout_s": 12.0 if (reconnects and m == 1) else 0.0,
             "camera_reconnects": reconnects if m == 1 else 0, "frames_skipped": 100,
             "live_delay_s_max": delay if kind != "file" else None,
             "live_delay_s_p95": (delay * 0.6) if kind != "file" else None,
             "people_best_camera": people - 3 if best is None else best}
        storage.save_minute(con, sid, m, {"class": c})
    if end:
        storage.end_session(con, sid, reason)
    return sid


@pytest.fixture
def con(tmp_path):
    c = storage.connect(tmp_path / "s.db")
    yield c
    c.close()


def _m(con, sid, tmp_path, **kw):
    res = ssum.summarise(con, [sid], scan_roots=[tmp_path / "scan"], **kw)
    return res["sessions"][0]["measures"], res


def test_good_two_camera_session_passes_every_measured_row(con, tmp_path):
    sid = _session(con)
    m, res = _m(con, sid, tmp_path)
    assert m["coverage"]["verdict"] == "PASS" and m["coverage"]["fused_mean"] == 30.0
    assert m["speed"]["verdict"] == "PASS" and m["speed"]["worst_s"] == 0.4
    assert m["reliability"]["verdict"] == "PASS"
    assert m["privacy"]["verdict"] == "PASS"
    assert m["visible"]["verdict"] == "NOT MEASURED"        # no observer sheet
    assert res["overall"]["visible"] == "NOT MEASURED" and res["overall"]["speed"] == "PASS"


def test_observer_sheet_fills_the_visible_row(con, tmp_path):
    sid = _session(con, people=30.0)
    good = tmp_path / "good.csv"
    good.write_text("minute,n_present,n_visible,n_head_down\n0,40,31,3\n" + "\n".join(
        f"{m},40,29,2" for m in (1, 2, 3)) + "\n")
    m, _ = _m(con, sid, tmp_path, sheets={sid: good})
    assert m["visible"]["verdict"] == "PASS" and "2.5 %" in m["visible"]["result"]
    bad = tmp_path / "bad.csv"
    bad.write_text("minute,n_present,n_visible,n_head_down\n0,40,38,3\n1,40,38,3\n")
    m, res = _m(con, sid, tmp_path, sheets={sid: bad})
    assert m["visible"]["verdict"] == "MISSED" and res["overall"]["visible"] == "MISSED"


def test_unusable_sheet_is_not_measured_with_the_reason(con, tmp_path):
    sid = _session(con)
    p = tmp_path / "names.csv"
    p.write_text("minute,n_visible,name\n0,30,Asha\n")
    m, _ = _m(con, sid, tmp_path, sheets={sid: p})
    assert m["visible"]["verdict"] == "NOT MEASURED" and "unexpected column" in m["visible"]["result"]


def test_fusion_below_best_single_camera_is_missed(con, tmp_path):
    sid = _session(con, people=25.0, best=28.0)
    m, _ = _m(con, sid, tmp_path)
    assert m["coverage"]["verdict"] == "MISSED" and "0 of 5 minutes" in m["coverage"]["result"]


def test_one_camera_coverage_does_not_apply(con, tmp_path):
    sid = _session(con, cameras=1)
    m, res = _m(con, sid, tmp_path)
    assert m["coverage"]["verdict"] == "N/A" and res["overall"]["coverage"] == "N/A"


def test_slow_minute_misses_live_speed(con, tmp_path):
    sid = _session(con, delay=2.4)
    m, _ = _m(con, sid, tmp_path)
    assert m["speed"]["verdict"] == "MISSED" and m["speed"]["minutes_over"] == 5


def test_video_file_has_no_live_speed(con, tmp_path):
    sid = _session(con, kind="file")
    m, _ = _m(con, sid, tmp_path)
    assert m["speed"]["verdict"] == "NOT MEASURED" and "video file" in m["speed"]["result"]


@pytest.mark.parametrize("reason,end,verdict,text", [
    ("stopped_by_user", True, "PASS", "Ctrl+C"),
    ("stopped_by_system", True, "PASS", "Terminal closed"),
    ("camera_lost", True, "MISSED", "not recovered"),
    ("error: MemoryError", True, "MISSED", "crash"),
    ("completed", False, "MISSED", "never finished"),
    (None, True, "NOT MEASURED", "older version"),
])
def test_reliability_from_how_the_session_ended(con, tmp_path, reason, end, verdict, text):
    sid = _session(con, reason=reason, end=end, reconnects=1)
    m, _ = _m(con, sid, tmp_path)
    assert m["reliability"]["verdict"] == verdict and text in m["reliability"]["result"]


def test_recovered_drop_is_counted_and_passes(con, tmp_path):
    sid = _session(con, reconnects=2)
    m, _ = _m(con, sid, tmp_path)
    assert m["reliability"]["verdict"] == "PASS" and "2 camera reconnect(s), 12 s of outage" in m["reliability"]["result"]


def test_media_file_written_during_the_session_fails_privacy(con, tmp_path):
    sid = _session(con)
    scan = tmp_path / "scan" / "outputs"
    scan.mkdir(parents=True)
    (scan / "frame.jpg").write_bytes(b"x")
    old = scan / "old_slide.png"
    old.write_bytes(b"x")
    os.utime(old, (time.time() - 86400 * 3, time.time() - 86400 * 3))   # long before the session: ignored
    m, _ = _m(con, sid, tmp_path)
    assert m["privacy"]["verdict"] == "MISSED" and "1 image/video/audio file" in m["privacy"]["result"]
    assert "frame.jpg" in m["privacy"]["result"]


def test_audit_off_or_network_stop_fails_privacy(con, tmp_path):
    sid = _session(con, checks=dict(CHECKS_ON, audit_connections=False))
    m, _ = _m(con, sid, tmp_path)
    assert m["privacy"]["verdict"] == "MISSED" and "switched off" in m["privacy"]["result"]
    sid = _session(con, reason="network_violation")
    m, _ = _m(con, sid, tmp_path)
    assert m["privacy"]["verdict"] == "MISSED" and m["reliability"]["verdict"] == "MISSED"


def test_small_group_value_fails_privacy(con, tmp_path):
    sid = _session(con)
    con.execute("UPDATE minutes SET people_mean=3, behaviour_people=3, head_up_pct=50 WHERE session_id=? AND minute=0",
                (sid,))
    con.commit()
    m, _ = _m(con, sid, tmp_path)
    assert m["privacy"]["verdict"] == "MISSED" and "small-group" in m["privacy"]["result"]


def test_several_sessions_overall_is_missed_if_any_is(con, tmp_path):
    a, b = _session(con), _session(con, delay=3.0)
    res = ssum.summarise(con, [a, b], scan_roots=[tmp_path / "scan"])
    assert res["overall"]["speed"] == "MISSED" and res["overall"]["reliability"] == "PASS"
    md = ssum.to_markdown(res)
    assert f"Session {a}" in md and f"Session {b}" in md and f"Session {b}, Live speed: missed" in md
    page = ssum.to_html(res)
    assert page.startswith("<!DOCTYPE html>") and "<script" not in page and "http" not in page


def test_unknown_session(con, tmp_path):
    with pytest.raises(ssum.SummaryError, match="not in this database"):
        ssum.summarise(con, [99])


def test_cli_writes_the_page_and_sets_the_exit_code(tmp_path):
    db = tmp_path / "s.db"
    c = storage.connect(db)
    good, slow = _session(c), _session(c, delay=2.2)
    c.close()
    out = tmp_path / "rep" / "summary"
    scan = ["--scan", str(tmp_path / "scan")]
    assert summarize_session.main(["--db", str(db), "--session", str(good), "--out", str(out)] + scan) == 0
    assert out.with_suffix(".html").exists() and out.with_suffix(".md").exists() and out.with_suffix(".json").exists()
    assert summarize_session.main(["--db", str(db), "--session", str(good), "--session", str(slow),
                                   "--out", str(out)] + scan) == 1
    assert summarize_session.main(["--db", str(tmp_path / "none.db"), "--session", "1"]) == 2
    # a bare sheet path is ambiguous with two sessions
    assert summarize_session.main(["--db", str(db), "--session", str(good), "--session", str(slow),
                                   "--sheet", "x.csv"] + scan) == 2


def test_parse_sheets():
    assert summarize_session.parse_sheets(["obs.csv"], [4]) == {4: Path("obs.csv")}
    assert summarize_session.parse_sheets(["4=a.csv", "5=b.csv"], [4, 5]) == {4: Path("a.csv"), 5: Path("b.csv")}
    with pytest.raises(ssum.SummaryError, match="not in --session"):
        summarize_session.parse_sheets(["6=a.csv"], [4, 5])


def test_simulated_session_end_to_end(tmp_path):
    """A real (simulated) run through the pipeline, then the summary from its database."""
    from ceapp import privacy
    from ceapp.config import load_config
    from ceapp.pipeline import run
    from ceapp.simulate import demo_setup

    over, sim = demo_setup(1, 2, 3)
    over["storage"] = {"database": str(tmp_path / "d.db")}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None)
    over["source"] = dict(over.get("source", {}), max_minutes=1)
    cfg = load_config(overrides=over)
    frame = np.zeros((720, 1280, 3), np.uint8)
    try:
        sid = run(cfg, frames=((i / 4, [frame, frame]) for i in range(300)), source_kind="file", quiet=True, sim=sim)
    finally:
        privacy.disable()
    con = sqlite3.connect(tmp_path / "d.db")
    res = ssum.summarise(con, [sid], scan_roots=[tmp_path])
    con.close()
    m = res["sessions"][0]["measures"]
    assert res["sessions"][0]["cameras"] == 2
    assert m["coverage"]["verdict"] in ("PASS", "MISSED")     # measured from the stored per-camera counts
    assert m["speed"]["verdict"] == "NOT MEASURED"            # a file is not a live camera
    assert m["reliability"]["verdict"] == "PASS"
    assert m["privacy"]["verdict"] == "PASS", m["privacy"]["result"]
