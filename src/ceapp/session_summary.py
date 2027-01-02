"""One-page session summary for Prof. Ramkumar: fills the pass-mark table of the class test plan
(docs/CLASS_TEST_PLAN_NEXT_SEMESTER.md, section 4) from the local database, one column per session.

Built only from stored class-level numbers (already suppressed under the k rule), the session's end
reason and privacy settings, and optionally the observer's counts-only sheet. No images, no names.

Each measure gets PASS, MISSED, NOT MEASURED (the data needed is not there, with the reason) or
N/A (does not apply, e.g. the 2-camera row for a 1-camera session). Missed pass marks are shown
as missed with the reason, never hidden (test plan, section 4).
"""
from __future__ import annotations

import html
import json
import sqlite3
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from . import disclosure, observer

PASS, MISSED, NOT_MEASURED, NA = "PASS", "MISSED", "NOT MEASURED", "N/A"
DELAY_PASS_S = 2.0
CLEAN_ENDS = ("completed", "stopped_by_user", "stopped_by_system")
# Files the app must never write. Any found that changed during the session fail the privacy row.
MEDIA_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp", ".heic",
             ".mp4", ".avi", ".mov", ".mkv", ".webm", ".h264", ".ts",
             ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".npy", ".npz"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache", "node_modules", ".venv", "venv"}

MEASURES = [
    ("visible", "Visible-student count", "median absolute error <= 10 % of class size"),
    ("coverage", "Coverage with 2 cameras", "fusion >= best single camera"),
    ("speed", "Live speed", f"delay stays < {DELAY_PASS_S:.0f} s for the whole lecture"),
    ("reliability", "Reliability", "0 crashes; every camera drop recovered"),
    ("privacy", "Privacy", "offline check on, no network stop, no media files, no small-group values"),
]


class SummaryError(ValueError):
    """The summary cannot be made; the message says why."""


def _r(v, nd=1):
    return None if v is None else round(float(v), nd)


def _session(con, sid: int) -> Dict:
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("PRAGMA table_info(sessions)")}
    row = con.execute("SELECT * FROM sessions WHERE id=?", (sid,)).fetchone()
    if row is None:
        raise SummaryError(f"Session {sid} is not in this database.")
    s = dict(row)
    if "end_reason" not in cols:
        s["end_reason"] = None
    try:
        s["settings"] = json.loads(s.get("settings_json") or "{}")
    except ValueError:
        s["settings"] = {}
    mcols = {r[1] for r in con.execute("PRAGMA table_info(minutes)")}
    want = ["minute", "people_mean", "cameras", "camera_dropout_s", "camera_reconnects", "frames_skipped",
            "live_delay_s_max", "live_delay_s_p95", "people_best_camera", "fps", "latency_ms_mean"]
    sel = ", ".join(c if c in mcols else f"NULL AS {c}" for c in want)
    s["minutes"] = [dict(r) for r in con.execute(f"SELECT {sel} FROM minutes WHERE session_id=? ORDER BY minute",
                                                  (sid,))]
    return s


def _vals(rows, key):
    return [r[key] for r in rows if r.get(key) is not None]


# ------------------------------------------------------------------ the five measures

def measure_visible(con, sid: int, sheet_path: Optional[Path], class_size: Optional[int], k: int) -> Dict:
    if sheet_path is None:
        return {"verdict": NOT_MEASURED, "result": "no observer sheet given"}
    try:
        sheet = observer.read_sheet(Path(sheet_path))
        res = observer.compare(sheet, observer.session_minutes(con, sid), class_size, k)
    except observer.SheetError as e:
        return {"verdict": NOT_MEASURED, "result": f"observer sheet not usable: {e}"}
    if res["passed"] is None:
        return {"verdict": NOT_MEASURED, "result": "no app minute matches the sheet's slots", "detail": res}
    return {"verdict": PASS if res["passed"] else MISSED,
            "result": f"median error {res['median_abs_error']} students = {res['median_abs_error_pct_of_class']} % "
                      f"of {res['class_size']} ({res['slots_compared']} slots)",
            "detail": res}


def measure_coverage(s: Dict) -> Dict:
    cams = s["settings"].get("cameras") or max(_vals(s["minutes"], "cameras") or [1])
    if cams < 2:
        return {"verdict": NA, "result": f"{cams} camera"}
    if s["settings"].get("camera_fusion") == "front_camera_only":
        return {"verdict": NOT_MEASURED,
                "result": "cameras not calibrated, so nothing was fused: the counts came from the front camera "
                          "only (calibrate each camera with calibrate_camera.py and list them in config.yaml)"}
    pairs = [(r["people_mean"], r["people_best_camera"]) for r in s["minutes"]
             if r.get("people_mean") is not None and r.get("people_best_camera") is not None]
    if not pairs:
        return {"verdict": NOT_MEASURED, "result": "no per-camera counts stored (recorded by an older version)"}
    fused = sum(p for p, _ in pairs) / len(pairs)
    best = sum(b for _, b in pairs) / len(pairs)
    ok_min = sum(p >= b - 0.05 for p, b in pairs)
    return {"verdict": PASS if fused >= best - 0.05 else MISSED,
            "result": f"fusion {fused:.1f} vs best single camera {best:.1f} students on average; "
                      f"fusion >= single in {ok_min} of {len(pairs)} minutes",
            "fused_mean": round(fused, 2), "best_single_mean": round(best, 2)}


def measure_speed(s: Dict) -> Dict:
    mx = _vals(s["minutes"], "live_delay_s_max")
    if not mx:
        kind = s.get("source_kind") or "unknown"
        why = "video file, not live cameras" if kind == "file" else "no live delay stored (older version?)"
        return {"verdict": NOT_MEASURED, "result": why}
    worst = max(mx)
    p95 = _vals(s["minutes"], "live_delay_s_p95")
    over = sum(v >= DELAY_PASS_S for v in mx)
    skipped = sum(_vals(s["minutes"], "frames_skipped"))
    res = f"worst {worst:.2f} s"
    if p95:
        res += f", worst-minute 95th percentile {max(p95):.2f} s"
    res += f"; {over} minute(s) at or over {DELAY_PASS_S:.0f} s; {skipped} old frames skipped (by design)"
    return {"verdict": PASS if worst < DELAY_PASS_S else MISSED, "result": res, "worst_s": round(worst, 3),
            "minutes_over": over, "note": "from frame arrival in the app to result; camera and network delay "
                                          "not included"}


def measure_reliability(s: Dict) -> Dict:
    reason = s.get("end_reason")
    rec = sum(_vals(s["minutes"], "camera_reconnects"))
    out_s = sum(_vals(s["minutes"], "camera_dropout_s"))
    drops = f"{rec} camera reconnect(s), {out_s:.0f} s of outage"
    if s.get("ended_at") is None:
        return {"verdict": MISSED, "result": f"session never finished (power loss, crash or killed); {drops}"}
    if reason is None:
        return {"verdict": NOT_MEASURED, "result": f"end reason not stored (older version); {drops}"}
    if reason in CLEAN_ENDS:
        how = {"completed": "ran to the end", "stopped_by_user": "stopped with Ctrl+C",
               "stopped_by_system": "stopped by the computer (Terminal closed or shutdown), data saved"}[reason]
        return {"verdict": PASS, "result": f"no crash ({how}); {drops}" + (", all recovered" if rec else "")}
    if reason == "camera_lost":
        return {"verdict": MISSED, "result": f"a camera stayed down and was not recovered; {drops}"}
    if reason == "network_violation":
        return {"verdict": MISSED, "result": "stopped by the network check (see Privacy row)"}
    return {"verdict": MISSED, "result": f"crash ({reason}); {drops}"}


def media_files_written(roots: Iterable[Path], t0: float, t1: float) -> List[str]:
    """Image, video, audio or array files under roots that changed between t0 and t1 (names only)."""
    found = []
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        stack = [root]
        while stack:
            d = stack.pop()
            try:
                entries = list(d.iterdir())
            except OSError:
                continue
            for p in entries:
                if p.is_dir():
                    if p.name not in SKIP_DIRS:
                        stack.append(p)
                elif p.suffix.lower() in MEDIA_EXT:
                    try:
                        mt = p.stat().st_mtime
                    except OSError:
                        continue
                    if t0 <= mt <= t1:
                        found.append(str(p))
    return sorted(found)


def measure_privacy(con, s: Dict, k: int, scan_roots: Iterable[Path]) -> Dict:
    problems, notes = [], []
    checks = s["settings"].get("privacy_checks")
    if s.get("end_reason") == "network_violation":
        problems.append("stopped: a connection that is neither local nor an approved camera")
    if checks is None:
        notes.append("privacy settings not stored (older version)")
    elif not checks.get("audit_connections"):
        problems.append("network audit was switched off")
    t0 = float(s["started_at"])
    t1 = float(s["ended_at"] or time.time()) + 60
    media = media_files_written(scan_roots, t0, t1)
    if media:
        problems.append(f"{len(media)} image/video/audio file(s) written during the session, e.g. {media[0]}")
    tag = f"s{s['id']} "
    small = [v for v in disclosure.audit_database(con, k) if tag in v or f"session {s['id']}:" in v]
    if small:
        problems.append(f"{len(small)} small-group value(s) stored (run audit_privacy.py --fix)")
    if problems:
        return {"verdict": MISSED, "result": "; ".join(problems)}
    if checks is None:
        return {"verdict": NOT_MEASURED, "result": "; ".join(notes + ["no media files, no small-group values"])}
    off = "required" if checks.get("require_offline") else "on"
    return {"verdict": PASS, "result": f"network audit {off}, no unapproved connection, no media files written, "
                                       f"no small-group values (k={k})"}


# ------------------------------------------------------------------ assemble

def summarise(con, session_ids: List[int], sheets: Optional[Dict[int, Path]] = None,
              class_size: Optional[int] = None, k: int = 5, scan_roots: Iterable[Path] = ()) -> Dict:
    if not session_ids:
        raise SummaryError("Give at least one session number.")
    sheets = sheets or {}
    scan_roots = list(scan_roots)
    out = {"made_at": time.strftime("%Y-%m-%d %H:%M"), "k": k, "sessions": []}
    for sid in session_ids:
        s = _session(con, sid)
        mins = s["minutes"]
        dur = None if s.get("ended_at") is None else (s["ended_at"] - s["started_at"]) / 60.0
        info = {"id": sid, "label": s["label"], "date": time.strftime("%Y-%m-%d %H:%M", time.localtime(s["started_at"])),
                "duration_min": _r(dur), "minutes_recorded": len(mins),
                "cameras": s["settings"].get("cameras") or max(_vals(mins, "cameras") or [1]),
                "model": s.get("model"), "device": s.get("device"), "source": s.get("source_kind"),
                "end_reason": s.get("end_reason"),
                "people_mean": _r(sum(_vals(mins, "people_mean")) / len(_vals(mins, "people_mean")))
                if _vals(mins, "people_mean") else None,
                "analysed_fps": _r(sum(_vals(mins, "fps")) / len(_vals(mins, "fps")), 2) if _vals(mins, "fps") else None}
        info["measures"] = {
            "visible": measure_visible(con, sid, sheets.get(sid), class_size, k),
            "coverage": measure_coverage(s),
            "speed": measure_speed(s),
            "reliability": measure_reliability(s),
            "privacy": measure_privacy(con, s, k, scan_roots),
        }
        out["sessions"].append(info)
    overall = {}
    for key, _, _ in MEASURES:
        vs = [x["measures"][key]["verdict"] for x in out["sessions"]]
        judged = [v for v in vs if v in (PASS, MISSED)]
        overall[key] = (MISSED if MISSED in judged else PASS) if judged else (NA if all(v == NA for v in vs)
                                                                               else NOT_MEASURED)
    out["overall"] = overall
    return out


def _missed_lines(res: Dict) -> List[str]:
    lines = []
    for x in res["sessions"]:
        for key, name, _ in MEASURES:
            m = x["measures"][key]
            if m["verdict"] in (MISSED, NOT_MEASURED):
                lines.append(f"Session {x['id']}, {name}: {m['verdict'].lower()} - {m['result']}")
    return lines


def to_markdown(res: Dict) -> str:
    ss = res["sessions"]
    L = ["# Class test summary", "",
         f"Made {res['made_at']} from the local database (class-level numbers only; no video, images or names).", "",
         "| Session | Label | Date | Minutes recorded (wall time) | Cameras | Students seen (mean) | Analysed fps | Ended |",
         "|---|---|---|---|---|---|---|---|"]
    d = lambda v: "-" if v is None else v  # noqa: E731
    for x in ss:
        L.append(f"| {x['id']} | {x['label']} | {x['date']} | {x['minutes_recorded']} ({d(x['duration_min'])} min) | {x['cameras']} | "
                 f"{d(x['people_mean'])} | {d(x['analysed_fps'])} | {d(x['end_reason'])} |")
    L += ["", "## Pass marks (test plan, section 4)", "",
          "| Measure | Pass mark | " + " | ".join(f"Session {x['id']}" for x in ss) + " | Overall |",
          "|---|---|" + "---|" * len(ss) + "---|"]
    for key, name, mark in MEASURES:
        cells = [f"**{x['measures'][key]['verdict']}**: {x['measures'][key]['result']}" for x in ss]
        L.append(f"| {name} | {mark} | " + " | ".join(cells) + f" | **{res['overall'][key]}** |")
    missed = _missed_lines(res)
    L += ["", "## What did not pass or was not measured", ""]
    L += [f"- {m}" for m in missed] if missed else ["- Nothing: every measured pass mark was met."]
    L += ["", "## Notes", "",
          "- Live speed is measured from the moment a frame reaches the app to its result; the camera's own "
          "encoding and the network add to this (a few hundred ms for a typical IP camera).",
          "- The visible-student row needs the observer's sheet (`--sheet`); without it the row is not measured.",
          "- What worked / what to change (fill in by hand):", "  - ", "  - "]
    return "\n".join(L) + "\n"


_COLOR = {PASS: "#0a7d32", MISSED: "#b3261e", NOT_MEASURED: "#7a5d00", NA: "#555"}


def to_html(res: Dict) -> str:
    e = lambda v: html.escape("-" if v is None else str(v))  # noqa: E731
    ss = res["sessions"]

    def badge(v):
        return f'<b style="color:{_COLOR.get(v, "#000")}">{e(v)}</b>'

    head = "".join(f"<th>Session {x['id']}</th>" for x in ss)
    rows = []
    for key, name, mark in MEASURES:
        cells = "".join(f"<td>{badge(x['measures'][key]['verdict'])}<br><small>{e(x['measures'][key]['result'])}"
                        f"</small></td>" for x in ss)
        rows.append(f"<tr><th>{e(name)}</th><td><small>{e(mark)}</small></td>{cells}"
                    f"<td>{badge(res['overall'][key])}</td></tr>")
    info = "".join(f"<tr><td>{x['id']}</td><td>{e(x['label'])}</td><td>{e(x['date'])}</td><td>{x['minutes_recorded']} ({e(x['duration_min'])} min)</td>"
                   f"<td>{x['cameras']}</td><td>{e(x['people_mean'])}</td><td>{e(x['analysed_fps'])}</td>"
                   f"<td>{e(x['end_reason'])}</td></tr>" for x in ss)
    missed = _missed_lines(res)
    mlist = "".join(f"<li>{e(m)}</li>" for m in missed) or "<li>Nothing: every measured pass mark was met.</li>"
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Class test summary</title>
<style>
body{{font:14px/1.4 system-ui,-apple-system,Segoe UI,sans-serif;max-width:1000px;margin:24px auto;padding:0 16px;color:#111}}
table{{border-collapse:collapse;width:100%;margin:8px 0 16px}}th,td{{border:1px solid #ccc;padding:6px 8px;text-align:left;vertical-align:top}}
th{{background:#f3f3f3}}h1{{font-size:20px}}h2{{font-size:16px;margin-top:20px}}small{{color:#333}}
.blank{{border-bottom:1px solid #999;height:22px}}@media print{{body{{margin:0}}}}
</style></head><body>
<h1>Class test summary</h1>
<p>Made {e(res['made_at'])} from the local database. Class-level numbers only; no video, images or names.</p>
<table><tr><th>Session</th><th>Label</th><th>Date</th><th>Minutes recorded (wall time)</th><th>Cameras</th><th>Students seen (mean)</th>
<th>Analysed fps</th><th>Ended</th></tr>{info}</table>
<h2>Pass marks (test plan, section 4)</h2>
<table><tr><th>Measure</th><th>Pass mark</th>{head}<th>Overall</th></tr>{''.join(rows)}</table>
<h2>What did not pass or was not measured</h2><ul>{mlist}</ul>
<h2>Notes</h2>
<p><small>Live speed is measured from the moment a frame reaches the app to its result; the camera's own encoding
and the network add to this. The visible-student row needs the observer's counts-only sheet.</small></p>
<p>What worked / what to change:</p><div class="blank"></div><div class="blank"></div><div class="blank"></div>
</body></html>
"""
