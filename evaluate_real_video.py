"""Score the app against human observers on approved video (docs/validation_protocol.md).

    python evaluate_real_video.py --session 7 --label "front cam" \\
        --snapshots obsA_snapshots.csv obsB_snapshots.csv \\
        --events obsA_events.csv obsB_events.csv --out results/lesson7_front.json

Observer files (made WITHOUT seeing the app's output; see docs/annotation_guidelines.md):

snapshots CSV, one row per coded snapshot (every 30 s):
    t_s,n_visible,n_head_raised,n_head_lowered,n_facing_front,n_arm_raised
events CSV, one row per observed class-level action onset (no names, no seat numbers):
    t_s,action          (action: hand_raise, stand_up, stretch, turn_to_peer)

Outputs (JSON + printed summary):
- observer agreement: ICC(2,1) and Krippendorff's alpha (interval) on per-minute shares;
  Krippendorff's alpha on per-minute action counts
- app vs observer mean, per indicator: MAE, bias, Bland-Altman limits, ICC(2,1), n minutes,
  with a 95% CI for MAE from a bootstrap over 5-minute blocks
- actions, per type: precision, recall and F1 from per-minute counts
  (TP = sum min(app, obs); FP = sum max(0, app - obs); FN = sum max(0, obs - app)).
  The app stores no event times (privacy), so this is count-based within minutes
- processing speed: median/p10 analysed frames per second and p95 latency
Only minutes the app published (>= min group) are scored; how many were suppressed is reported.
"""

import argparse
import csv
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import evaluation as ev  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402

SHARES = {"head_up_pct": "n_head_raised", "looking_down_pct": "n_head_lowered", "facing_front_pct": "n_facing_front"}
ACTIONS = {"hand_raise": "act_hand_raise", "stand_up": "act_stand_up", "stretch": "act_stretch",
           "turn_to_peer": "act_turn_to_peer"}


def read_snapshots(path):
    per = defaultdict(lambda: defaultdict(list))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            m = int(float(r["t_s"]) // 60)
            vis = float(r["n_visible"])
            if vis <= 0:
                continue
            for app_col, obs_col in SHARES.items():
                if r.get(obs_col) not in (None, ""):
                    per[m][app_col].append(100.0 * float(r[obs_col]) / vis)
    return {m: {k: float(np.mean(v)) for k, v in d.items()} for m, d in per.items()}


def read_events(path):
    out = defaultdict(lambda: defaultdict(int))
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[int(float(r["t_s"]) // 60)][r["action"].strip()] += 1
    return out


def count_prf(app_counts, obs_counts):
    tp = sum(min(a, o) for a, o in zip(app_counts, obs_counts))
    fp = sum(max(0, a - o) for a, o in zip(app_counts, obs_counts))
    fn = sum(max(0, o - a) for a, o in zip(app_counts, obs_counts))
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f1 = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
    return {"tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1}


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--snapshots", nargs="*", default=[])
    ap.add_argument("--events", nargs="*", default=[])
    ap.add_argument("--out")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    con.row_factory = sqlite3.Row
    rows = {r["minute"]: dict(r) for r in con.execute("SELECT * FROM minutes WHERE session_id=?", (a.session,))}
    if not rows:
        sys.exit(f"No minutes for session {a.session}")
    src = con.execute("SELECT source_kind, label FROM sessions WHERE id=?", (a.session,)).fetchone()
    report = {"session": a.session, "label": a.label, "source_kind": src[0] if src else None,
              "minutes": len(rows), "minutes_suppressed": sum(1 for r in rows.values() if r.get("insufficient"))}
    if report["source_kind"] == "simulated":
        report["WARNING"] = "simulated session: these numbers are NOT real-world validation"
    published = sorted(m for m, r in rows.items() if not r.get("insufficient"))

    # ---- shares
    obs = [read_snapshots(p) for p in a.snapshots]
    report["shares"] = {}
    for col in SHARES:
        mins = [m for m in published if rows[m].get(col) is not None and any(col in o.get(m, {}) for o in obs)]
        if not mins:
            continue
        obs_mean = [float(np.mean([o[m][col] for o in obs if col in o.get(m, {})])) for m in mins]
        app_v = [rows[m][col] for m in mins]
        res = ev.agreement(obs_mean, app_v)
        blocks = ev.blocks(list(range(len(mins))), 5)
        stat = lambda bl: float(np.mean([abs(app_v[i] - obs_mean[i]) for b in bl for i in b]))
        res["mae_ci_blocks"] = ev.cluster_bootstrap(blocks, stat)[1:]
        if len(obs) >= 2:
            both = [m for m in mins if all(col in o.get(m, {}) for o in obs[:2])]
            if len(both) >= 3:
                res["observer_icc21"] = ev.icc_2_1(np.array([[obs[0][m][col], obs[1][m][col]] for m in both]))
            res["observer_alpha_interval"] = ev.krippendorff_alpha(
                [[o.get(m, {}).get(col) for o in obs] for m in mins], "interval")
        report["shares"][col] = res

    # ---- actions (count-based within minutes)
    evs = [read_events(p) for p in a.events]
    report["actions"] = {}
    if evs:
        for act, col in ACTIONS.items():
            mins = [m for m in published if rows[m].get(col) is not None]
            if not mins:
                continue
            obs_c = [int(round(np.mean([e.get(m, {}).get(act, 0) for e in evs]))) for m in mins]
            app_c = [int(rows[m][col]) for m in mins]
            res = count_prf(app_c, obs_c)
            if len(evs) >= 2:
                res["observer_alpha_counts"] = ev.krippendorff_alpha(
                    [[e.get(m, {}).get(act, 0) for e in evs] for m in mins], "interval")
            report["actions"][act] = res

    # ---- speed
    fps = [r["fps"] for r in rows.values() if r.get("fps")]
    lat = [r["latency_ms_p95"] for r in rows.values() if r.get("latency_ms_p95")]
    report["speed"] = {"fps_median": float(np.median(fps)) if fps else None,
                       "fps_p10": float(np.percentile(fps, 10)) if fps else None,
                       "latency_p95_ms_median": float(np.median(lat)) if lat else None}
    print(json.dumps(report, indent=2, default=str))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
