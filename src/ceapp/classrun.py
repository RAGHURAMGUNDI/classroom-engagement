"""One command to start a live class session on a laptop or Mac.

    python run_class.py                          # cameras from config.yaml
    python run_class.py --camera 0               # built-in webcam
    python run_class.py --camera 0 --camera 1    # two cameras (fused)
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
from typing import Dict, List, Optional

from . import readiness
from .config import PROJECT_ROOT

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
    ap.add_argument("--preview", action="store_true", help="show the first camera in a window (never saved)")
    ap.add_argument("--probe-timeout", type=float, default=10.0, help="seconds to wait for a camera's first frame")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None, opener=None, runner=None, popen=subprocess.Popen) -> int:
    """Exit codes: 0 = ok, 2 = a check failed (nothing was started)."""
    args = parse_args(argv)
    print("Checking this computer before class...")
    checks, cfg = readiness.run_checks(args.config, build_overrides(args), opener=opener,
                                       probe_timeout_s=args.probe_timeout)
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
    try:
        sid = runner(cfg, preview=args.preview)
    except BaseException:
        if dash is not None:
            dash.terminate()
        raise
    print(f"\nSession {sid} saved. Open it in the dashboard to review.")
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
