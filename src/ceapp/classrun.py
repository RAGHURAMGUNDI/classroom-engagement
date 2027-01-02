"""One command to start a live class session on a laptop or Mac.

    python run_class.py                          # cameras from config.yaml
    python run_class.py --camera 0               # built-in webcam
    python run_class.py --camera 0 --camera 1    # two cameras (fused only if calibrated in config.yaml)
    python run_class.py --check-only             # only run the checks
    ./run_class.sh ...                           # same, activates .venv first

It checks Python, config.yaml, the model files, storage and every camera (one frame is read
into memory and dropped), prints what is wrong and how to fix it, then starts the session and
the local dashboard (http://127.0.0.1:8501). Ctrl+C ends the session and saves the data so far.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import subprocess
import sys
import time
from typing import Dict, List, Optional

from pathlib import Path

from . import readiness
from .config import PROJECT_ROOT, project_path

DASHBOARD_PORT = 8501


def build_overrides(args) -> Dict:
    over: Dict = {"source": {}, "model": {}}
    cams = list(args.camera or [])
    if len(cams) == 1:
        over["source"]["input"] = cams[0]
        over["cameras"] = []                      # a single --camera replaces the configured cameras
    elif len(cams) > 1:
        over["cameras"] = [{"input": c, "role": "front" if i == 0 else "aux"} for i, c in enumerate(cams)]
    over["source"]["label"] = args.label or f"Class {_dt.datetime.now():%Y-%m-%d %H:%M}"
    if args.minutes:
        over["source"]["max_minutes"] = args.minutes
    if args.fps:
        over["source"]["process_fps"] = args.fps
    if args.preset:
        over["model"]["preset"] = args.preset
    if args.device:
        over["model"]["device"] = args.device
    return over


def start_dashboard(port: int = DASHBOARD_PORT, popen=subprocess.Popen) -> Optional[subprocess.Popen]:
    """Start the Streamlit dashboard bound to this computer only. Returns None if Streamlit is missing."""
    try:
        import streamlit  # noqa: F401
    except ImportError:
        return None
    cmd = [sys.executable, "-m", "streamlit", "run", str(PROJECT_ROOT / "dashboard" / "app.py"),
           "--server.address", "127.0.0.1", "--server.port", str(port), "--server.headless", "true",
           "--browser.gatherUsageStats", "false"]
    return popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def write_summary(cfg: Dict, sid: int) -> Optional[Path]:
    """Write the one-page pass-mark summary for this session next to the database
    (outputs/reports/summary_<sid>.html). The observer row stays empty until summarize_session.py
    is run with the observer's sheet. Never stops the shutdown: problems are printed instead."""
    import sqlite3

    from . import session_summary as ssum

    db = project_path(cfg["storage"]["database"])
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            res = ssum.summarise(con, [int(sid)], k=cfg["privacy"]["min_group_size"], scan_roots=[project_path(".")])
        finally:
            con.close()
        out = db.parent / "reports" / f"summary_{sid}.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(ssum.to_html(res), encoding="utf-8")
        out.with_suffix(".md").write_text(ssum.to_markdown(res), encoding="utf-8")
    except Exception as e:   # the session itself is already saved
        print(f"Summary not written ({e}). Make it later with: python summarize_session.py --session {sid}")
        return None
    rows = ", ".join(f"{name}: {res['sessions'][0]['measures'][key]['verdict']}" for key, name, _ in ssum.MEASURES)
    print(f"Summary: {out}\n  {rows}")
    print(f"  Add the observer's counts: python summarize_session.py --session {sid} --sheet <observer.csv>")
    return out


def latest_session(cfg: Dict, since: float) -> Optional[int]:
    """Id of the newest session started at or after `since` (the one this run created), or None."""
    import sqlite3

    db = project_path(cfg["storage"]["database"])
    if not db.exists():
        return None
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        try:
            row = con.execute("SELECT MAX(id) FROM sessions WHERE started_at >= ?", (since - 1.0,)).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    return int(row[0]) if row and row[0] is not None else None


def parse_args(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(prog="run_class", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", action="append",
                    help="webcam number (0, 1) or rtsp:// address of an approved LAN camera; repeat for 2-3 "
                         "cameras. Default: the cameras in config.yaml")
    ap.add_argument("--label", help="session name shown in the dashboard (default: 'Class <date time>')")
    ap.add_argument("--minutes", type=float, help="stop after this many minutes (default: until Ctrl+C)")
    ap.add_argument("--fps", type=float, help="frames per second to analyse")
    ap.add_argument("--preset", choices=["lightweight", "balanced", "crowded"])
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--config", help="config file (default: config.yaml)")
    ap.add_argument("--check-only", action="store_true", help="run the checks and exit")
    ap.add_argument("--no-dashboard", action="store_true", help="do not start the dashboard")
    ap.add_argument("--no-summary", action="store_true",
                    help="do not write the one-page pass-mark summary at the end")
    ap.add_argument("--preview", action="store_true", help="show the first camera in a window (never saved)")
    ap.add_argument("--probe-timeout", type=float, default=10.0, help="seconds to wait for a camera's first frame")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None, opener=None, runner=None, popen=subprocess.Popen) -> int:
    """Exit codes: 0 = ok, 2 = a check failed (nothing was started), 3 = the session stopped early
    (camera lost or network check; what was recorded is saved), 130 = Ctrl+C during the checks."""
    args = parse_args(argv)
    print("Checking this computer before class...")
    try:
        checks, cfg = readiness.run_checks(args.config, build_overrides(args), opener=opener,
                                           probe_timeout_s=args.probe_timeout)
    except KeyboardInterrupt:
        print("\nStopped during the checks. Nothing was started or saved.")
        return 130
    print(readiness.format_checks(checks))
    if not readiness.ready(checks):
        print("\nNot started: fix the FAIL lines above and run the same command again.")
        return 2
    if args.check_only:
        print("\nAll checks passed. Start the class with the same command without --check-only.")
        return 0

    dash = None
    if not args.no_dashboard:
        dash = start_dashboard(popen=popen)
        if dash is None:
            print("Dashboard not started (Streamlit is not installed); the session still runs.")
        else:
            print(f"Dashboard: http://127.0.0.1:{DASHBOARD_PORT}  (this computer only)")
    n = len(readiness.camera_inputs(cfg))
    print(f"\nStarting '{cfg['source']['label']}' with {n} camera(s). Press Ctrl+C to end the class; "
          "the data so far is saved.")
    if runner is None:
        from .pipeline import run as runner
    from .pipeline import CameraLost, NetworkViolation
    started_at = time.time()
    try:
        sid = runner(cfg, preview=args.preview)
    except (CameraLost, NetworkViolation) as e:
        # Expected ways for a class to stop early: say what happened in plain words, keep what was
        # recorded and still write the summary (its reliability row records the stop).
        if dash is not None:
            dash.terminate()
        sid = latest_session(cfg, started_at)
        print(f"\nThe session stopped early: {e}")
        if isinstance(e, CameraLost):
            print("  Check the camera's cable/power and network, then start again with the same command "
                  "(a new session is started; check-cameras shows whether the camera sends pictures).")
        if sid is None:
            print("  Nothing was recorded.")
            return 3
        print(f"  The minutes recorded until then are saved as session {sid}.")
        if not args.no_summary:
            write_summary(cfg, sid)
        return 3
    except BaseException:
        if dash is not None:
            dash.terminate()
        raise
    print(f"\nSession {sid} saved. Open it in the dashboard to review.")
    if not args.no_summary:
        write_summary(cfg, sid)
    if dash is not None:
        try:
            print("Dashboard still open. Press Ctrl+C again to close it.")
            dash.wait()
        except KeyboardInterrupt:
            pass
        finally:
            dash.terminate()
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
