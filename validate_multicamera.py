"""Multi-camera stress test on the SIMULATOR (review issue 4). Not real-world validation.

For each scenario the full per-frame path of the app (features -> occlusion ->
calibrated room coordinates -> teacher removal -> fusion; SessionProcessor.build_people)
is run on simulated two-camera footage, and every fused person is matched to the
simulated students (nearest seat within `match_radius` m). Per frame we count:

- recall:        students inside some camera's view that were found (within 1 m)
- duplicates:    extra fused people matched to an already-found student (double counting)
- unmatched:     fused people more than 1 m from every student (badly located or spurious)
- localisation:  median and 90th percentile distance (m) of found people from their seat
- count error:   fused count - true count
- posture agreement: for found students, "head down" from the measured nose height
  vs the simulated state (the habitually-low-head student is left out)
- hand agreement: measured hand-raised vs simulated, for found students

Scenarios vary calibration-point error (pixels), camera latency and jitter, whether
the latency is corrected (cameras[i].time_offset_s), partial field of view, and room
density. Everything is simulated: the simulator shares the app's geometric
assumptions (flat floor, seated height 1.6 shoulder widths), so these numbers are an
upper bound on real performance.

    python validate_multicamera.py [--minutes 3]
Writes outputs/multicamera_validation.csv and prints a table.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import storage  # noqa: E402
from ceapp.config import load_config, merge  # noqa: E402
from ceapp.pipeline import SessionProcessor, camera_specs  # noqa: E402
from ceapp.simulate import SyntheticPose, demo_setup  # noqa: E402

SCENARIOS = [
    # name, cameras, kwargs for demo_setup
    ("1 camera, 6x6", 1, {}),
    ("2 cameras, ideal", 2, {}),
    ("2 cameras, calibration error 5 px", 2, {"calib_noise_px": 5}),
    ("2 cameras, calibration error 15 px", 2, {"calib_noise_px": 15}),
    ("2 cameras, calibration error 30 px", 2, {"calib_noise_px": 30}),
    ("2 cameras, calibration error 15 px, only 4 points", 2, {"calib_noise_px": 15, "calib_points": 4}),
    ("2 cameras, side camera 1.5 s late, NOT corrected", 2, {"cam_delay_s": [0, 1.5]}),
    ("2 cameras, side camera 1.5 s late, corrected", 2, {"cam_delay_s": [0, 1.5], "time_offset_s": [0, 1.5]}),
    ("2 cameras, jitter 0-0.5 s (fps mismatch)", 2, {"cam_jitter_s": [0, 0.5]}),
    ("2 cameras, side camera sees 60% of room", 2, {"cam_fov_x": [(0, 1), (0, 0.6)]}),
    ("1 camera, dense 10x9, heavy occlusion", 1, {"rows": 10, "cols": 9, "occlusion_drop": 0.9}),
    ("2 cameras, dense 10x9, heavy occlusion", 2, {"rows": 10, "cols": 9, "occlusion_drop": 0.9}),
    ("2 cameras, dense + 15 px + 1.5 s uncorrected", 2,
     {"rows": 10, "cols": 9, "occlusion_drop": 0.9, "calib_noise_px": 15, "cam_delay_s": [0, 1.5]}),
]


def run_scenario(cams, kw, minutes, seed, dt=0.5, match_radius=1.0):
    over, sim = demo_setup(minutes, cams, seed, **kw)
    cfg = load_config(overrides=merge(over, {"privacy": {"retention_days": None}}))
    specs = camera_specs(cfg)
    con = storage.connect(Path(":memory:"))
    sid = storage.start_session(con, "multicam-validation", "simulated", "synthetic", "cpu", {})
    proc = SessionProcessor(cfg, con, sid, specs)
    pose = SyntheticPose(sim)
    thr = cfg["features"]["head_up_ratio"]
    truth_pts = np.array([[st.x, st.d] for st in sim.students])
    tot = {"truth": 0, "found": 0, "dup": 0, "false": 0, "abs_err": 0.0, "err": 0.0, "frames": 0,
           "loc": [], "post_ok": 0, "post_n": 0, "hand_ok": 0, "hand_n": 0, "hand_true": 0, "hand_hit": 0}
    t = 0.0
    while t < minutes * 60:
        results = [pose(None, t=t + s["time_offset_s"], cam=i) for i, s in enumerate(specs)]
        people, _ = proc.build_people(results, [(720, 1280)] * len(specs))
        world_t = t  # truth = the world at the reference camera's time
        snap_t, students, _, _ = sim._snapshot(world_t)
        in_view = sim.true_count_seen()
        matched = {}
        for p in people:
            if p.room is None:
                continue
            d = np.linalg.norm(truth_pts - p.room, axis=1)
            j = int(np.argmin(d))
            if d[j] > match_radius:
                tot["false"] += 1
            elif j in matched:
                tot["dup"] += 1
            else:
                matched[j] = p
                tot["loc"].append(float(d[j]))
        tot["truth"] += in_view
        tot["found"] += len(matched)
        tot["err"] += len(people) - in_view
        tot["abs_err"] += abs(len(people) - in_view)
        tot["frames"] += 1
        for j, p in matched.items():
            st = students[j]
            if not st.low_head and p.pitch is not None and st.stand_until < snap_t:
                tot["post_n"] += 1
                tot["post_ok"] += int((p.pitch < thr) == (st.state == "down"))
            if p.hand_raised is not None:
                truth_hand = st.hand_until >= snap_t and st.stretch_until < snap_t
                tot["hand_n"] += 1
                tot["hand_ok"] += int(bool(p.hand_raised) == truth_hand)
                tot["hand_true"] += int(truth_hand)
                tot["hand_hit"] += int(truth_hand and bool(p.hand_raised))
        t += dt
    con.close()
    T = max(tot["truth"], 1)
    return {
        "recall": round(tot["found"] / T, 3),
        "duplicates_per_100": round(100 * tot["dup"] / T, 2),
        "false_per_100": round(100 * tot["false"] / T, 2),
        "count_bias": round(tot["err"] / tot["frames"], 2),
        "count_mae": round(tot["abs_err"] / tot["frames"], 2),
        "loc_err_median_m": round(float(np.median(tot["loc"])), 3) if tot["loc"] else None,
        "loc_err_p90_m": round(float(np.percentile(tot["loc"], 90)), 3) if tot["loc"] else None,
        "posture_agreement": round(tot["post_ok"] / max(tot["post_n"], 1), 3),
        "hand_agreement": round(tot["hand_ok"] / max(tot["hand_n"], 1), 4),
        "hand_recall": round(tot["hand_hit"] / tot["hand_true"], 3) if tot["hand_true"] else None,
        "true_in_view": round(tot["truth"] / tot["frames"], 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=3)
    ap.add_argument("--seeds", type=int, default=2)
    a = ap.parse_args()
    rows = []
    hdr = ("scenario", "recall", "dup/100", "unmatched/100", "count bias", "count MAE", "loc med/p90 m", "posture",
           "hand", "hand recall")
    print("SIMULATED data only. " + " | ".join(hdr))
    for name, cams, kw in SCENARIOS:
        res = [run_scenario(cams, kw, a.minutes, seed) for seed in range(3, 3 + a.seeds)]
        agg = {k: (round(float(np.mean([r[k] for r in res if r[k] is not None])), 3)
                   if any(r[k] is not None for r in res) else None) for k in res[0]}
        rows.append({"scenario": name, **agg})
        print(f"{name:50s} {agg['recall']:.3f} | {agg['duplicates_per_100']:5.2f} | {agg['false_per_100']:5.2f} | "
              f"{agg['count_bias']:+6.2f} | {agg['count_mae']:5.2f} | {agg['loc_err_median_m']:.2f}/{agg['loc_err_p90_m']:.2f} | "
              f"{agg['posture_agreement']:.3f} | "
              f"{agg['hand_agreement']:.4f} | {agg['hand_recall']}")
    out = ROOT / "outputs" / "multicamera_validation.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
