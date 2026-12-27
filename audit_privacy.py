"""Check a results database against the small-group rules (docs/privacy.md, R1/R2/R5/R6).

    python audit_privacy.py                      # database from config.yaml
    python audit_privacy.py path/to/file.db --fix
Exit code 0 = no violations.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp import disclosure, storage  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("db", nargs="?", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--k", type=int, default=cfg["privacy"]["min_group_size"])
    ap.add_argument("--fix", action="store_true", help="re-apply suppression to the stored rows")
    a = ap.parse_args()
    if not Path(a.db).exists():
        sys.exit(f"No database at {a.db}")
    con = storage.connect(Path(a.db))
    v = disclosure.audit_database(con, a.k)
    for line in v[:50]:
        print("VIOLATION ", line)
    if a.fix and v:
        disclosure.sanitize_database(con, a.k)
        v = disclosure.audit_database(con, a.k)
        print(f"After fix: {len(v)} violation(s).")
    print("OK: no small-group values stored." if not v else f"{len(v)} violation(s).")
    sys.exit(0 if not v else 1)


if __name__ == "__main__":
    main()
