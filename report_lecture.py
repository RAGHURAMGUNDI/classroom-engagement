"""Write the post-lecture research report for a session (self-contained, offline HTML).

    python report_lecture.py --session 3            # -> outputs/reports/session_3.html
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import disclosure, storage  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.report import build_report  # noqa: E402


def write_report(db: Path, sid: int, k: int, out: Path = None) -> Path:
    con = storage.connect(db)
    disclosure.sanitize_database(con, k)
    out = out or ROOT / "outputs" / "reports" / f"session_{sid}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_report(con, sid, k), encoding="utf-8")
    con.close()
    return out


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--out")
    a = ap.parse_args()
    p = write_report(Path(a.db), a.session, cfg["privacy"]["min_group_size"], Path(a.out) if a.out else None)
    print(f"Report: {p}")


if __name__ == "__main__":
    main()
