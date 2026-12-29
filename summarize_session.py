"""One-page summary of class-test sessions for Prof. Ramkumar (test plan, sections 4 and 6).

    python summarize_session.py --session 12
    python summarize_session.py --session 12 --session 13 --sheet 12=observer_wk3.csv --sheet 13=observer_wk4.csv
    python summarize_session.py --session 12 --sheet observer_wk3.csv --class-size 60

Fills the pass-mark table from the local database (one column per session) and writes
<out>.md and <out>.html (default outputs/reports/summary_<sessions>). Open the HTML in a browser
and print it, or paste the Markdown into an email.
Exit code 0 = every measured pass mark met, 1 = at least one missed, 2 = could not make the summary.
"""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp import session_summary as ssum  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402


def parse_sheets(items, sessions):
    """'12=path.csv' pairs; a bare path is allowed when there is exactly one session."""
    out = {}
    for it in items or []:
        if "=" in it and it.split("=", 1)[0].strip().isdigit():
            sid, p = it.split("=", 1)
            out[int(sid)] = Path(p)
        elif len(sessions) == 1:
            out[sessions[0]] = Path(it)
        else:
            raise ssum.SummaryError(f"--sheet {it}: with several sessions write --sheet <session>=<file>.")
    unknown = sorted(set(out) - set(sessions))
    if unknown:
        raise ssum.SummaryError(f"--sheet given for session(s) {unknown} that are not in --session.")
    return out


def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Fill the class-test pass-mark table from the local database.")
    ap.add_argument("--session", type=int, action="append", required=True, help="session number (repeat for more)")
    ap.add_argument("--sheet", action="append", help="observer sheet: <session>=<file.csv> (or just the file "
                                                     "for one session)")
    ap.add_argument("--class-size", type=int, default=None, help="default: largest n_present on each sheet")
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--out", default=None, help="output path without extension")
    ap.add_argument("--scan", action="append", default=None,
                    help="folder to check for image/video/audio files written during the session "
                         "(default: the project folder)")
    a = ap.parse_args(argv)
    try:
        if not Path(a.db).exists():
            raise ssum.SummaryError(f"No database at {a.db}")
        sheets = parse_sheets(a.sheet, a.session)
        scan = [Path(p) for p in a.scan] if a.scan else [project_path(".")]
        con = sqlite3.connect(a.db)
        try:
            res = ssum.summarise(con, a.session, sheets, a.class_size, cfg["privacy"]["min_group_size"], scan)
        finally:
            con.close()
    except ssum.SummaryError as e:
        print(f"Cannot make the summary: {e}")
        return 2
    name = "summary_" + "_".join(str(s) for s in a.session)
    out = Path(a.out) if a.out else project_path("outputs") / "reports" / name
    out.parent.mkdir(parents=True, exist_ok=True)
    md = ssum.to_markdown(res)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    out.with_suffix(".html").write_text(ssum.to_html(res), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(md)
    print(f"Saved {out.with_suffix('.html')}, {out.with_suffix('.md')} and {out.with_suffix('.json')}")
    return 1 if ssum.MISSED in res["overall"].values() else 0


if __name__ == "__main__":
    sys.exit(main())
