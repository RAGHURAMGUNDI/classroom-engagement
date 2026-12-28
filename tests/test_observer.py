"""Observer comparison for the class test (test plan section 4): sheet checks, the measure, the pass mark."""
import json
import sqlite3
import sys
from pathlib import Path

import pytest

from ceapp import observer, storage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import compare_observer  # noqa: E402


def _sheet(tmp_path, text, name="obs.csv"):
    p = tmp_path / name
    p.write_text(text)
    return p


def _db(tmp_path, people, looking_down=None, behaviour=None):
    con = storage.connect(tmp_path / "s.db")
    sid = storage.start_session(con, "test", "stream", "synthetic", "cpu", {})
    for m, n in people.items():
        storage.save_minute(con, sid, m, {"class": {"people_mean": n, "behaviour_people": (behaviour or {}).get(m, n),
                                                    "looking_down_pct": (looking_down or {}).get(m)}})
    storage.end_session(con, sid)
    con.close()
    return tmp_path / "s.db", sid


def test_template_has_exactly_the_count_columns():
    head = (ROOT / "data/examples/observer_class_test_TEMPLATE.csv").read_text().splitlines()[0]
    assert tuple(head.split(",")) == observer.COLUMNS


@pytest.mark.parametrize("text,msg", [
    ("minute,n_visible,name\n0,30,Asha\n", "unexpected column"),
    ("minute,n_present\n0,30\n", "missing column"),
    ("minute,n_present,n_visible\n0,30,x\n", "must be a number"),
    ("minute,n_present,n_visible\n0,30,2.5\n", "whole number"),
    ("minute,n_present,n_visible\n0,30,20\n0,30,21\n", "appears twice"),
    ("minute,n_present,n_visible\n0,30,31\n", "more students visible"),
    ("minute,n_present,n_visible\n", "no rows"),
])
def test_bad_sheets_are_refused_with_a_clear_message(tmp_path, text, msg):
    with pytest.raises(observer.SheetError, match=msg):
        observer.read_sheet(_sheet(tmp_path, text))


def test_measure_and_pass_mark(tmp_path):
    sheet = observer.read_sheet(_sheet(tmp_path, "minute,n_present,n_visible,n_head_down\n"
                                                 "0,40,30,3\n5,40,32,4\n10,40,34,2\n15,40,30,\n"))
    db, sid = _db(tmp_path, {0: 29.0, 5: 35.0, 10: 34.4, 16: 30.0}, looking_down={0: 10.0, 5: 20.0},
                  behaviour={0: 29.0, 5: 35.0})
    con = sqlite3.connect(db)
    res = observer.compare(sheet, observer.session_minutes(con, sid))
    con.close()
    assert res["class_size"] == 40
    assert res["slots_compared"] == 3 and res["slots_without_app_minute"] == [15]
    # errors |29-30|=1, |35-32|=3, |34.4-34|=0.4 -> median 1.0 -> 2.5 % of 40
    assert res["median_abs_error"] == 1.0 and res["median_abs_error_pct_of_class"] == 2.5
    assert res["passed"] is True
    s0, s1 = res["slots"][:2]
    assert s0["app_head_down"] == 2.9 and s1["app_head_down"] == 7.0
    assert res["slots"][2]["app_head_down"] is None          # not published for that minute
    # an explicit class size changes the verdict
    con = sqlite3.connect(db)
    small = observer.compare(sheet, observer.session_minutes(con, sid), class_size=8)
    con.close()
    assert small["median_abs_error_pct_of_class"] == 12.5 and small["passed"] is False


def test_small_groups_hide_the_head_down_numbers(tmp_path):
    sheet = observer.read_sheet(_sheet(tmp_path, "minute,n_present,n_visible,n_head_down\n0,6,4,1\n"))
    res = observer.compare(sheet, {0: {"people_mean": 4.0, "behaviour_people": 4.0, "looking_down_pct": 25.0}})
    assert res["slots"][0]["observer_head_down"] is None and res["slots"][0]["app_head_down"] is None


def test_class_size_must_be_known():
    with pytest.raises(observer.SheetError, match="Class size"):
        observer.compare([{"minute": 0, "n_present": None, "n_visible": 10, "n_head_down": None}], {})


def test_command_line_writes_table_and_json_and_sets_exit_code(tmp_path, capsys):
    db, sid = _db(tmp_path, {0: 20.0, 5: 22.0})
    sheet = _sheet(tmp_path, "minute,n_present,n_visible,n_head_down\n0,25,20,2\n5,25,21,2\n")
    out = tmp_path / "rep"
    assert compare_observer.main(["--sheet", str(sheet), "--session", str(sid), "--db", str(db), "--out", str(out)]) == 0
    md = out.with_suffix(".md").read_text()
    assert "| Visible-student count |" in md and "PASS" in md
    assert json.loads(out.with_suffix(".json").read_text())["median_abs_error"] == 0.5
    # missed pass mark -> exit 1; unknown session -> exit 2
    bad = _sheet(tmp_path, "minute,n_present,n_visible\n0,25,10\n5,25,10\n", "bad.csv")
    assert compare_observer.main(["--sheet", str(bad), "--session", str(sid), "--db", str(db), "--out", str(out)]) == 1
    assert compare_observer.main(["--sheet", str(sheet), "--session", "999", "--db", str(db), "--out", str(out)]) == 2
    assert "not in this database" in capsys.readouterr().out
