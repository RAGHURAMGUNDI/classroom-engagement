"""Compare a session's per-minute counts with the human observer's sheet (class test plan, sections 3-4).

The observer writes counts only, one row per 5-minute slot, never names:

    minute,n_present,n_visible,n_head_down
    0,42,38,4
    5,44,40,6

``minute`` is minutes since the session started (the time printed when the session began).
The app's number for that minute is ``people_mean`` (average people seen in that minute).

Measure and pass mark (set in advance, docs/CLASS_TEST_PLAN_NEXT_SEMESTER.md section 4):
    visible-student count: median absolute error <= 10 % of class size.
Class size is the largest ``n_present`` on the sheet unless given explicitly.
The head-down comparison is reported for information only (no pass mark), and only for slots
where the observer saw at least k students, so no small-group number is shown.
"""
from __future__ import annotations

import csv
import sqlite3
import statistics
from pathlib import Path
from typing import Dict, List, Optional

COLUMNS = ("minute", "n_present", "n_visible", "n_head_down")
PASS_MARK_PCT = 10.0


class SheetError(ValueError):
    """The observer sheet cannot be used; the message says what to fix."""


def read_sheet(path: Path) -> List[Dict]:
    """Read and check an observer sheet. Only the four count columns are allowed (no names, no notes)."""
    path = Path(path)
    if not path.exists():
        raise SheetError(f"Observer sheet not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as f:
        rd = csv.DictReader(f)
        cols = [c.strip() for c in (rd.fieldnames or [])]
        extra = [c for c in cols if c not in COLUMNS]
        if extra:
            raise SheetError(f"{path.name}: unexpected column(s) {extra}. The sheet holds counts only: "
                             f"{', '.join(COLUMNS)} (no names or free-text notes).")
        missing = [c for c in ("minute", "n_visible") if c not in cols]
        if missing:
            raise SheetError(f"{path.name}: missing column(s) {missing}. Use data/examples/"
                             "observer_class_test_TEMPLATE.csv.")
        rows, seen = [], set()
        for line, raw in enumerate(rd, start=2):
            r = {k.strip(): (v or "").strip() for k, v in raw.items() if k}
            if not any(r.values()):
                continue
            out = {}
            for c in COLUMNS:
                v = r.get(c, "")
                if v == "":
                    if c in ("minute", "n_visible"):
                        raise SheetError(f"{path.name} line {line}: '{c}' is empty.")
                    out[c] = None
                    continue
                try:
                    num = float(v)
                except ValueError:
                    raise SheetError(f"{path.name} line {line}: '{c}' must be a number, got '{v}'.") from None
                if num < 0 or num != int(num):
                    raise SheetError(f"{path.name} line {line}: '{c}' must be a whole number >= 0, got '{v}'.")
                out[c] = int(num)
            if out["minute"] in seen:
                raise SheetError(f"{path.name} line {line}: minute {out['minute']} appears twice.")
            seen.add(out["minute"])
            if out["n_present"] is not None and out["n_visible"] > out["n_present"]:
                raise SheetError(f"{path.name} line {line}: more students visible ({out['n_visible']}) "
                                 f"than present ({out['n_present']}).")
            rows.append(out)
    if not rows:
        raise SheetError(f"{path.name}: no rows.")
    return sorted(rows, key=lambda r: r["minute"])


def session_minutes(con: sqlite3.Connection, session_id: int) -> Dict[int, Dict]:
    con.row_factory = sqlite3.Row
    if con.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone() is None:
        raise SheetError(f"Session {session_id} is not in this database.")
    rows = con.execute("SELECT minute, people_mean, behaviour_people, looking_down_pct FROM minutes "
                       "WHERE session_id=? ORDER BY minute", (session_id,)).fetchall()
    return {int(r["minute"]): dict(r) for r in rows}


def compare(sheet: List[Dict], minutes: Dict[int, Dict], class_size: Optional[int] = None, k: int = 5) -> Dict:
    present = [r["n_present"] for r in sheet if r["n_present"] is not None]
    size = class_size or (max(present) if present else None)
    if not size:
        raise SheetError("Class size unknown: fill n_present on the sheet or pass --class-size.")
    slots, errs = [], []
    for r in sheet:
        m = minutes.get(r["minute"])
        app = None if m is None or m.get("people_mean") is None else round(float(m["people_mean"]), 1)
        slot = {"minute": r["minute"], "observer_present": r["n_present"], "observer_visible": r["n_visible"],
                "app_visible": app, "error": None if app is None else round(app - r["n_visible"], 1)}
        if app is not None:
            errs.append(abs(app - r["n_visible"]))
        # head down, information only; hidden when either side is a small group
        slot["observer_head_down"] = r["n_head_down"] if r["n_visible"] >= k else None
        hd = None
        if m is not None and r["n_visible"] >= k and m.get("looking_down_pct") is not None:
            base = m.get("behaviour_people") or m.get("people_mean")
            if base is not None and base >= k:
                hd = round(float(m["looking_down_pct"]) / 100.0 * float(base), 1)
        slot["app_head_down"] = hd
        slots.append(slot)
    med = statistics.median(errs) if errs else None
    med_pct = None if med is None else round(100.0 * med / size, 1)
    res = {"class_size": size, "slots": slots, "slots_compared": len(errs),
           "slots_without_app_minute": [s["minute"] for s in slots if s["app_visible"] is None],
           "median_abs_error": None if med is None else round(med, 2), "median_abs_error_pct_of_class": med_pct,
           "mean_signed_error": round(statistics.fmean([s["error"] for s in slots if s["error"] is not None]), 2)
           if errs else None,
           "pass_mark_pct": PASS_MARK_PCT,
           "passed": None if med_pct is None else med_pct <= PASS_MARK_PCT}
    return res


def to_markdown(res: Dict, session_id: int) -> str:
    verdict = {True: "PASS", False: "MISSED", None: "NOT MEASURED (no matching minutes)"}[res["passed"]]
    lines = [f"# Observer comparison, session {session_id}", "",
             f"Class size used: {res['class_size']}. Slots compared: {res['slots_compared']}.", "",
             "| Measure | Result | Pass mark | Verdict |", "|---|---|---|---|",
             f"| Visible-student count | median absolute error {res['median_abs_error']} students "
             f"({res['median_abs_error_pct_of_class']} % of class) | <= {res['pass_mark_pct']:.0f} % of class size | {verdict} |",
             "", "| Minute | Observer present | Observer visible | App visible | App - observer | "
             "Observer head down | App head down (info) |", "|---|---|---|---|---|---|---|"]
    dash = lambda v: "-" if v is None else v  # noqa: E731
    for s in res["slots"]:
        lines.append(f"| {s['minute']} | {dash(s['observer_present'])} | {s['observer_visible']} | {dash(s['app_visible'])} | "
                     f"{dash(s['error'])} | {dash(s['observer_head_down'])} | {dash(s['app_head_down'])} |")
    if res["slots_without_app_minute"]:
        lines += ["", f"No app data for minute(s) {res['slots_without_app_minute']} (camera down, session not "
                      "running, or the minute was suppressed); these are left out of the median."]
    lines += ["", "Head-down numbers are for information only; there is no pass mark for them. "
                  "Counts only: no names, images or video were used."]
    return "\n".join(lines) + "\n"
