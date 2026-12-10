"""Analyse a video file, webcam or camera stream and save per-minute indicators.

Examples:
    python process_video.py --input data/sample.mp4 --label "Test lecture 1"
    python process_video.py --input 0 --label "Webcam test" --preview
    python process_video.py --demo            # simulated class, no model needed
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp.config import load_config  # noqa: E402
from ceapp.pipeline import run, synthetic_source  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="path to config file (default: config.yaml)")
    ap.add_argument("--input", help="video file, webcam number, or rtsp:// address")
    ap.add_argument("--label", help="name for this session in the dashboard")
    ap.add_argument("--preset", choices=["lightweight", "balanced", "crowded"])
    ap.add_argument("--device", choices=["cpu", "cuda", "mps"])
    ap.add_argument("--fps", type=float, help="frames per second to analyse")
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--preview", action="store_true", help="show a live window (never saved)")
    ap.add_argument("--demo", action="store_true", help="simulated 45-minute class for trying the dashboard")
    args = ap.parse_args()

    over = {"source": {}, "model": {}}
    if args.input is not None:
        over["source"]["input"] = args.input
    if args.label:
        over["source"]["label"] = args.label
    if args.fps:
        over["source"]["process_fps"] = args.fps
    if args.max_minutes:
        over["source"]["max_minutes"] = args.max_minutes
    if args.preset:
        over["model"]["preset"] = args.preset
    if args.device:
        over["model"]["device"] = args.device

    if args.demo:
        over["model"]["backend"] = "synthetic"
        over["source"]["label"] = args.label or "DEMO - simulated class (not real data)"
        cfg = load_config(args.config, over)
        minutes = args.max_minutes or 45
        sid = run(cfg, frames=synthetic_source(minutes, cfg["source"]["process_fps"]), source_kind="simulated")
    else:
        cfg = load_config(args.config, over)
        sid = run(cfg, preview=args.preview)
    print(f"\nDone. Saved as session {sid}. Open the dashboard to see it:  ./run_dashboard.sh")


if __name__ == "__main__":
    main()
