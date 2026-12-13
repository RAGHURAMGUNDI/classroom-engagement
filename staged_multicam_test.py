"""Staged multi-camera test: does fusing cameras find more people than one camera?

Plan, scenarios and consent rules: docs/multicamera_test_plan.md.

Three commands:

  # 1) Dry run of the WHOLE procedure on the simulator (no cameras, no people). SIMULATED.
  python staged_multicam_test.py simulate

  # 2) Real staged run: an empty classroom, 2+ calibrated cameras in config.yaml (cameras: ...),
  #    consenting volunteers sitting as the scenario's seat sheet says. Live only: frames are
  #    processed in memory and never saved. Logs anonymous room positions per camera and fused.
  python staged_multicam_test.py run --scenario S4_blocked --seconds 90 --confirm-consent

  #    Mock lecture (almost-live use): a 20-30 min class taught as normal, with late arrivals and
  #    early leavers written in the seat sheet's from_s / to_s columns; live counts every 5 s.
  python staged_multicam_test.py run --scenario S8_mock_lecture --seconds 1500 --confirm-consent \
         --seats data/staged/S8_mock_lecture_seats.csv

  # 0) Before test day: which seats each camera can see (blind spots and overlap), from the
  #    calibration only.
  python staged_multicam_test.py coverage --seats data/staged/seat_plan.csv --size 1920x1080

  # 3) Score a run against its hand-written seat sheet.
  python staged_multicam_test.py score --seats data/staged/S4_blocked_seats.csv \
         --points outputs/staged/S4_blocked_points.csv

What is logged in step 2 (outputs/staged/<scenario>_points.csv): t_s, source (cam0, cam1, ...,
fused), x_m, y_m. No images, no keypoints, no identities. Delete the files after scoring.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import netaudit, privacy, storage  # noqa: E402
from ceapp.config import load_config, merge, project_path  # noqa: E402
from ceapp.pipeline import SessionProcessor, build_pose, camera_specs, open_sources  # noqa: E402
from ceapp.research import staged_eval as se  # noqa: E402

OUT = ROOT / "outputs" / "staged"
COLS = ("source", "frames", "recall", "recall_front", "recall_middle", "recall_back", "recall_blocked",
        "duplicates_per_100", "spurious_per_100", "count_bias", "loc_median_m")


def _write_points(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t_s", "source", "x_m", "y_m"])
        w.writerows(rows)


def _frame_rows(t, people, alone):
    rows = []
    for name, ps in [(f"cam{i}", v) for i, v in enumerate(alone)] + [("fused", people)]:
        pts = [p.room for p in ps if p.room is not None]
        rows += [[round(t, 2), name, round(float(x), 3), round(float(y), 3)] for x, y in pts] or [[round(t, 2), name, "", ""]]
    return rows


def print_table(res, title):
    print(title)
    print(" | ".join(COLS))
    order = [k for k in res if k.startswith("cam")] + ["best_single", "fused"]
    for k in order:
        r = res.get(k)
        if not r or not r.get("frames"):
            continue
        name = f"best single ({r['source']})" if k == "best_single" else k
        print(" | ".join([f"{name:22s}"] + [str(r.get(c)) for c in COLS[1:]]))


# ------------------------------------------------------------------ simulate

SIM_SCENARIOS = [
    # name, demo_setup kwargs: a stand-in for each physical scenario of the plan
    ("S1_sparse", {"rows": 4, "cols": 4, "occlusion_drop": 0.6}),
    ("S2_full_room", {"rows": 8, "cols": 8, "occlusion_drop": 0.8}),
    ("S3_dense_blocked", {"rows": 10, "cols": 9, "occlusion_drop": 0.9}),
    ("S4_calibration_15px", {"rows": 8, "cols": 8, "occlusion_drop": 0.8, "calib_noise_px": 15}),
]


def _sim_seats(sim):
    """Seat sheet from the simulator's truth. 'blocked' = another student sits in the row
    directly in front (less than 1.2 m) and within 0.25 m sideways, i.e. right behind someone."""
    st = sim.students
    seats = []
    for i, s in enumerate(st):
        blk = any(j != i and 0 < s.d - o.d < 1.2 and abs(s.x - o.x) < 0.25 for j, o in enumerate(st))
        seats.append({"seat_id": str(i), "x": s.x, "y": s.d, "blocked": blk})
    return seats


def cmd_simulate(a):
    from ceapp.simulate import SyntheticPose, demo_setup
    summary = {}
    for name, kw in SIM_SCENARIOS:
        over, sim = demo_setup(a.seconds / 60, 2, a.seed, **kw)
        cfg = load_config(overrides=merge(over, {"privacy": {"retention_days": None}}))
        specs = camera_specs(cfg)
        con = storage.connect(Path(":memory:"))
        sid = storage.start_session(con, "staged-sim", "simulated", "synthetic", "cpu", {})
        proc = SessionProcessor(cfg, con, sid, specs)
        pose = SyntheticPose(sim)
        rows, t = [], 0.0
        while t < a.seconds:
            results = [pose(None, t=t + s["time_offset_s"], cam=i) for i, s in enumerate(specs)]
            people, _, alone = proc.build_people(results, [(720, 1280)] * len(specs), return_views=True)
            rows += _frame_rows(t, people, alone)
            t += 0.5
        con.close()
        pts_path = OUT / f"SIM_{name}_points.csv"
        _write_points(pts_path, rows)
        seats = _sim_seats(sim)
        res = se.compare(se.load_points(pts_path), seats, match_radius_m=a.match_radius)
        v = se.verdict(res)
        print_table(res, f"\nSIMULATED, not real data: {name} ({len(seats)} seats, "
                         f"{sum(s['blocked'] for s in seats)} blocked)")
        print("criteria:", v)
        summary[name] = {"results": res, "verdict": v}
    (OUT / "SIM_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"\nSaved {OUT / 'SIM_summary.json'} (SIMULATED)")


# ------------------------------------------------------------------ live run

def cmd_run(a):
    if not a.confirm_consent:
        sys.exit("Refusing to start: pass --confirm-consent only when every person in the room has signed the "
                 "staged-test consent form and the approval in docs/multicamera_test_plan.md is in place.")
    cfg = load_config(a.config)
    specs = camera_specs(cfg)
    if len(specs) < 2 or any(s["h"] is None for s in specs):
        sys.exit("Needs 2 or more cameras in config.yaml, each with room_points (run calibrate_camera.py first).")
    approved = cfg["privacy"].get("approved_camera_hosts") or []
    cam_hosts = netaudit.check_camera_inputs([s["input"] for s in specs], approved)
    pose = build_pose(cfg, project_path(cfg["model"]["models_dir"]), None)
    frames, _ = open_sources([s["input"] for s in specs], [s["time_offset_s"] for s in specs],
                             cfg["source"].get("reconnect_timeout_s", 120))
    con = storage.connect(Path(":memory:"))       # nothing goes into the real database
    sid = storage.start_session(con, f"staged {a.scenario}", "staged", pose.name, pose.device, {})
    proc = SessionProcessor(cfg, con, sid, specs)
    seats = se.load_seats(a.seats) if a.seats else None
    rows, t_start, next_t, fps, last_print = [], None, 0.0, [], -1e9
    print(f"Scenario {a.scenario}: live processing for {a.seconds} s. No frames are saved. Ctrl+C to stop early.")
    with privacy.guard(cam_hosts + sorted(netaudit.resolve_hosts(cam_hosts)), active=cfg["privacy"]["block_network"]):
        try:
            for t, frame_list in frames:
                if t_start is None:
                    t_start = t
                if t - t_start >= a.seconds:
                    break
                if t + 1e-9 < next_t:
                    continue
                t0 = time.perf_counter()
                empty = (np.zeros((0, 17, 2)), np.zeros((0, 17)))
                results = [empty if fr is None else pose(fr) for fr in frame_list]
                hws = [(720, 1280) if fr is None else fr.shape[:2] for fr in frame_list]
                del frame_list
                people, _, alone = proc.build_people(results, hws, return_views=True)
                rows += _frame_rows(t - t_start, people, alone)
                fps.append(1.0 / max(time.perf_counter() - t0, 1e-6))
                if t - last_print >= a.print_every:      # live view: counts only, no images
                    last_print = t
                    rel = t - t_start
                    parts = [f"cam{i}={sum(p.room is not None for p in v)}" for i, v in enumerate(alone)]
                    parts.append(f"fused={sum(p.room is not None for p in people)}")
                    if seats:
                        parts.append(f"expected={sum(se.occupied_at(x, rel) for x in seats)}")
                    print(f"[{int(rel) // 60:02d}:{int(rel) % 60:02d}] " + "  ".join(parts)
                          + f"  ({np.median(fps[-20:]):.1f} frames/s)", flush=True)
                next_t = t + 1.0 / a.fps
        except KeyboardInterrupt:
            print("Stopped early.")
    con.close()
    path = OUT / f"{a.scenario}_points.csv"
    _write_points(path, rows)
    print(f"Saved {path}: {len({r[0] for r in rows})} analysed frames, "
          f"median {np.median(fps) if fps else 0:.1f} frames/s for all cameras together.")
    if seats:
        a.points, a.match_radius = str(path), 0.6
        cmd_score(a)


def cmd_score(a):
    cfg = load_config(a.config)
    room = cfg.get("room", {})
    res = se.compare(se.load_points(a.points), se.load_seats(a.seats), match_radius_m=a.match_radius,
                     front_until=room.get("front_until_m") or 4.0, middle_until=room.get("middle_until_m") or 7.0)
    v = se.verdict(res)
    print_table(res, f"Staged test (REAL cameras, volunteers): {Path(a.points).name}")
    print("criteria:", v)
    out = Path(a.points).with_suffix(".score.json")
    out.write_text(json.dumps({"results": res, "verdict": v, "criteria": se.CRITERIA}, indent=1))
    print(f"Saved {out}")


def cmd_coverage(a):
    cfg = load_config(a.config)
    specs = camera_specs(cfg)
    if any(s["h"] is None for s in specs):
        sys.exit("Every camera needs room_points (calibrate_camera.py) for a coverage check.")
    w, h = (int(v) for v in a.size.lower().split("x"))
    seats = se.load_seats(a.seats)
    cov = se.coverage(seats, [s["h"] for s in specs], [(w, h)] * len(specs))
    by_n = {}
    for sid, cams in cov.items():
        by_n.setdefault(len(cams), []).append(sid)
    print(f"Coverage from calibration only ({len(specs)} cameras, {w}x{h}); occlusion not modelled.")
    for k in sorted(by_n):
        label = "BLIND SPOT (no camera)" if k == 0 else "one camera only (no backup if hidden)" if k == 1 \
            else f"{k} cameras (fusion can help)"
        print(f"  {label}: {len(by_n[k])} seats" + (f" -> {', '.join(by_n[k][:20])}" if k <= 1 else ""))
    for c in range(len(specs)):
        print(f"  cam{c} sees {sum(c in v for v in cov.values())} of {len(seats)} seats")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("simulate"); s.add_argument("--seconds", type=float, default=60)
    s.add_argument("--seed", type=int, default=3); s.add_argument("--match-radius", type=float, default=0.6)
    r = sub.add_parser("run"); r.add_argument("--scenario", required=True); r.add_argument("--seconds", type=float, default=90)
    r.add_argument("--fps", type=float, default=2.0); r.add_argument("--config", default=None)
    r.add_argument("--confirm-consent", action="store_true")
    r.add_argument("--seats", default=None, help="seat sheet: live 'expected' count and automatic scoring at the end")
    r.add_argument("--print-every", type=float, default=5.0)
    v = sub.add_parser("coverage"); v.add_argument("--seats", required=True); v.add_argument("--size", default="1920x1080")
    v.add_argument("--config", default=None)
    c = sub.add_parser("score"); c.add_argument("--seats", required=True); c.add_argument("--points", required=True)
    c.add_argument("--match-radius", type=float, default=0.6); c.add_argument("--config", default=None)
    a = ap.parse_args()
    {"simulate": cmd_simulate, "run": cmd_run, "score": cmd_score, "coverage": cmd_coverage}[a.cmd](a)


if __name__ == "__main__":
    main()
