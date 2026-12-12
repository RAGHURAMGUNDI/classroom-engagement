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
from ceapp.config import merge  # noqa: E402
from ceapp.pipeline import run, synthetic_source  # noqa: E402
from ceapp.simulate import demo_setup  # noqa: E402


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
    ap.add_argument("--demo-cameras", type=int, default=1, choices=[1, 2], help="simulated cameras (2 = fusion)")
    ap.add_argument("--demo-multimodal", action="store_true",
                    help="simulated class WITH simulated audio, teacher consent, simulated observer annotations "
                         "and a post-lecture report (demo of the multimodal and teaching-strategy features)")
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

    if args.demo or args.demo_multimodal:
        minutes = args.max_minutes or 45
        demo_over, sim = demo_setup(minutes, args.demo_cameras)
        if args.label:
            demo_over["source"]["label"] = args.label
        sim_audio = None
        if args.demo_multimodal:
            from ceapp.audio.simaudio import SimAudio
            from ceapp.config import project_path
            ann = project_path("outputs") / "demo_annotations.csv"
            ann.parent.mkdir(exist_ok=True)
            names = {"lecture": "presentation", "qa": "questioning", "discussion": "group_discussion",
                     "individual_work": "independent_problem_solving"}
            ann.write_text("start_s,end_s,activity\n" + "".join(
                f"{a},{b},{names.get(p, 'transition')}\n" for a, b, p in sim.schedule if a < minutes * 60))
            demo_over["source"]["label"] = "DEMO - simulated class with simulated audio (not real data)"
            demo_over["audio"] = {"enabled": True, "approved": True}
            demo_over["teacher"] = dict(demo_over["teacher"], consent=True)
            demo_over["strategy"] = {"annotations_csv": str(ann), "auto_report": True}
            sim_audio = SimAudio(sim, seed=1)
        cfg = load_config(args.config, merge(over, demo_over))
        frames = synthetic_source(minutes, fps=cfg["sampling"]["max_fps"], cameras=args.demo_cameras)
        sid = run(cfg, frames=frames, source_kind="simulated", sim=sim, sim_audio=sim_audio)
    else:
        cfg = load_config(args.config, over)
        sid = run(cfg, preview=args.preview)
    print(f"\nDone. Saved as session {sid}. Open the dashboard to see it:  ./run_dashboard.sh")


if __name__ == "__main__":
    main()
