"""Compare a class session with the human observer's sheet (class test plan, section 4).

    python compare_observer.py --sheet observer_week3.csv --session 12
    python compare_observer.py --sheet observer_week3.csv --session 12 --class-size 60 --out outputs/reports/obs_12
Writes <out>.md (table for the summary) and <out>.json. Exit code 0 = pass mark met, 1 = missed,
2 = could not compare (the message says why).
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp import observer  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Compare app counts with the observer's 5-minute counts.")
    ap.add_argument("--sheet", required=True, help="observer CSV: minute,n_present,n_visible,n_head_down")
    ap.add_argument("--session", type=int, required=True, help="session number printed by run_class")
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--class-size", type=int, default=None, help="default: largest n_present on the sheet")
    ap.add_argument("--out", default=None, help="output path without extension (default outputs/reports/observer_<session>)")
    a = ap.parse_args(argv)
    try:
        if not Path(a.db).exists():
            raise observer.SheetError(f"No database at {a.db}")
        sheet = observer.read_sheet(Path(a.sheet))
        con = sqlite3.connect(a.db)
        try:
            minutes = observer.session_minutes(con, a.session)
        finally:
            con.close()
        res = observer.compare(sheet, minutes, a.class_size, cfg["privacy"]["min_group_size"])
    except observer.SheetError as e:
        print(f"Cannot compare: {e}")
        return 2
    out = Path(a.out) if a.out else project_path("outputs") / "reports" / f"observer_{a.session}"
    out.parent.mkdir(parents=True, exist_ok=True)
    md = observer.to_markdown(res, a.session)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(md)
    print(f"Saved {out.with_suffix('.md')} and {out.with_suffix('.json')}")
    return 0 if res["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
