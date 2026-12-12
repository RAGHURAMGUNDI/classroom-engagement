"""Estimate the time offset between cameras (recorded files), before processing.

    python estimate_camera_offsets.py front.mp4 side.mp4 --minutes 5
    python estimate_camera_offsets.py --simulate 1.5      # check the method on the simulator

Runs pose estimation on the first minutes of each recording, builds a class-level
signal per camera (mean head height of visible people), and finds the shift that
best lines them up. Put the result in config.yaml under cameras[i].time_offset_s.

Most reliable: start each recording with a deliberate sync event that all cameras
see (e.g. the teacher raises both arms for 2 s, or everyone is asked to stand).
The estimate is trusted only if the best shift is clearly better than any other
(second-best ratio < 0.6) and the peak correlation is at least 0.15.
No frame or keypoint is saved.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.features import person_features  # noqa: E402
from ceapp.research.fusion import estimate_time_offset, sync_signal  # noqa: E402


def signals_from_sim(delay_s: float, minutes: float, dt: float, seed: int = 5, jitter: float = 0.0):
    from ceapp.simulate import SimClassroom
    cfg = load_config()
    sim = SimClassroom(cameras=2, seed=seed, cam_delay_s=[0.0, delay_s], cam_jitter_s=[0.0, jitter])
    per = [[], []]
    t = 0.0
    while t < minutes * 60:
        sim.advance(t, dt)
        for ci in range(2):
            k, s = sim.render(ci, t)
            per[ci].append([person_features(k[j], s[j], cfg, cam=ci) for j in range(len(k))])
        t += dt
    return [sync_signal(p) for p in per]


def signals_from_files(paths, minutes: float, dt: float):
    import cv2
    from ceapp.pose import build_pose
    cfg = load_config()
    pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]))
    sigs = []
    for ci, path in enumerate(paths):
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        step = max(1, int(round(fps * dt)))
        per, i = [], 0
        while i < minutes * 60 * fps:
            ok, fr = cap.read()
            if not ok:
                break
            if i % step == 0:
                k, s = pose(fr)
                per.append([person_features(k[j], s[j], cfg, cam=ci, frame_hw=fr.shape[:2]) for j in range(len(k))])
            del fr
            i += 1
        cap.release()
        sigs.append(sync_signal(per))
    return sigs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--minutes", type=float, default=5)
    ap.add_argument("--dt", type=float, default=0.25, help="seconds between analysed frames")
    ap.add_argument("--max-lag", type=float, default=5.0)
    ap.add_argument("--simulate", type=float, default=None, help="true delay of simulated camera 1 (s)")
    a = ap.parse_args()
    if a.simulate is not None:
        sigs = signals_from_sim(a.simulate, a.minutes, a.dt)
        print(f"SIMULATED cameras, true offset of camera 1 = {a.simulate:+.2f} s")
    else:
        if len(a.files) < 2:
            sys.exit("Give at least two video files (camera 0 first).")
        sigs = signals_from_files(a.files, a.minutes, a.dt)
    for ci in range(1, len(sigs)):
        n = min(len(sigs[0]), len(sigs[ci]))
        off, r, ratio = estimate_time_offset(sigs[0][:n], sigs[ci][:n], a.dt, a.max_lag)
        if off is None:
            print(f"camera {ci}: could not estimate (signal too flat)")
            continue
        # A sharp, unique peak matters more than its height: pose noise keeps r low
        # even when the alignment is exact (checked on the simulator).
        trust = "OK" if r >= 0.15 and (ratio is not None and ratio < 0.6) else "NOT RELIABLE"
        print(f"camera {ci}: time_offset_s = {off:+.2f}  (peak correlation {r:.2f}, "
              f"second-best ratio {ratio if ratio is None else round(ratio, 2)})  {trust}")


if __name__ == "__main__":
    main()
