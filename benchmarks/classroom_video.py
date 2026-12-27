"""Run the real models on real CLASSROOM VIDEO clips that have NO per-student ground truth.

Built for OUC-CGE (real classrooms, 1280x720 webcams, ~10 s clips labelled low/medium/high group
engagement by the dataset authors; CC BY 4.0). Because there are no student boxes or counts,
this does NOT measure accuracy. It measures what can be measured honestly:

  * students found per frame (mean, median) and how STABLE that count is within a clip
    (people do not appear and vanish in 10 s, so large frame-to-frame jumps are detector errors)
  * agreement between presets (if two different models find very different numbers, at least one is wrong)
  * how many detections are big and clear enough for posture to be measured (shoulders >= 18 px)
  * speed per frame on this machine

Exploratory only: the share of measurable students with head up / facing front, split by the
authors' group-engagement label. This is an association with a human rating of observable
behaviour, on a few clips; it is not a validation and posture is not attention or engagement.

Folder layout: <root>/<level>/*.mp4 (as written by osf_fetch.py). Only aggregates are written.

    python benchmarks/classroom_video.py --root /mnt/ouc --presets lightweight balanced crowded --step 5
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

MIN_SHOULDER_PX = 18.0


def clip_stats(counts: List[int], feats: List[Dict], lat: List[float]) -> Dict:
    c = np.asarray(counts, float)
    meas = [f for f in feats if f["sw"] >= MIN_SHOULDER_PX and f["head_up"] is not None]
    hu = [f["head_up"] for f in meas]
    ff = [f["facing"] for f in meas if f["facing"] is not None]
    return {
        "frames": int(c.size),
        "count_mean": float(c.mean()) if c.size else None,
        "count_median": float(np.median(c)) if c.size else None,
        "count_cv": float(c.std() / c.mean()) if c.size and c.mean() > 0 else None,
        "count_abs_change_mean": float(np.abs(np.diff(c)).mean()) if c.size > 1 else None,
        "detections": len(feats),
        "measurable_share": len(meas) / len(feats) if feats else None,
        "shoulder_px_median": float(np.median([f["sw"] for f in feats])) if feats else None,
        "head_up_share": float(np.mean(hu)) if hu else None,
        "facing_front_share": float(np.mean(ff)) if ff else None,
        "latency_ms_median": float(np.median(lat)) if lat else None,
    }


def _mean(rows: List[Dict], key: str):
    v = [r[key] for r in rows if r.get(key) is not None]
    return {"mean": round(float(np.mean(v)), 3), "sd": round(float(np.std(v)), 3), "n_clips": len(v)} if v else None


def summarise(clips: Dict[str, Dict[str, Dict]], presets: List[str]) -> Dict:
    """clips[clip_id][preset] = clip_stats(...), plus clips[clip_id]['level']."""
    out = {"presets": {}, "preset_agreement": {}, "exploratory_by_engagement_label": {}}
    keys = ("count_mean", "count_cv", "count_abs_change_mean", "measurable_share", "shoulder_px_median",
            "head_up_share", "facing_front_share", "latency_ms_median")
    for p in presets:
        rows = [c[p] for c in clips.values() if p in c]
        out["presets"][p] = {k: _mean(rows, k) for k in keys}
        out["presets"][p]["clips"] = len(rows)
        out["presets"][p]["frames"] = int(sum(r["frames"] for r in rows))
        by = {}
        for lvl in sorted({c["level"] for c in clips.values()}):
            lr = [c[p] for c in clips.values() if c["level"] == lvl and p in c]
            by[lvl] = {k: _mean(lr, k) for k in ("count_mean", "head_up_share", "facing_front_share",
                                                 "measurable_share")}
        out["exploratory_by_engagement_label"][p] = by
    for i, a in enumerate(presets):
        for b in presets[i + 1:]:
            pairs = [(c[a]["count_mean"], c[b]["count_mean"]) for c in clips.values()
                     if a in c and b in c and c[a]["count_mean"] is not None and c[b]["count_mean"] is not None]
            if pairs:
                x, y = np.array(pairs).T
                r = float(np.corrcoef(x, y)[0, 1]) if len(pairs) > 2 and x.std() > 0 and y.std() > 0 else None
                out["preset_agreement"][f"{a}_vs_{b}"] = {
                    "clips": len(pairs), "mean_abs_count_diff": round(float(np.abs(x - y).mean()), 3),
                    "pearson_r_clip_counts": round(r, 3) if r is not None else None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"])
    ap.add_argument("--step", type=int, default=5, help="use every Nth frame")
    ap.add_argument("--out", default="results/classroom_video")
    a = ap.parse_args(argv)

    import cv2
    from ceapp.config import load_config
    from ceapp.features import person_features
    from ceapp.pose import RTMLibPose
    from common import ResourceSampler, dump, hardware_report

    cfg = load_config()
    vids = sorted(p for ext in ("mp4", "avi", "mov", "mkv") for p in glob.glob(f"{a.root}/**/*.{ext}", recursive=True))
    if not vids:
        raise SystemExit(f"no videos under {a.root}")
    clips: Dict[str, Dict] = {}
    for v in vids:
        clips[v] = {"level": Path(v).relative_to(a.root).parts[0]}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    res = {"dataset": "OUC-CGE (Ocean University of China), CC BY 4.0, OSF brd2c",
           "what_this_is": "real classroom video, real models; NO per-student ground truth, so no accuracy",
           "clips": len(vids), "step": a.step, "levels": {}, "hardware": hardware_report(), "resources": {}}
    for c in clips.values():
        res["levels"][c["level"]] = res["levels"].get(c["level"], 0) + 1
    for preset in a.presets:
        tiles = preset.endswith("+tiles")
        pose = RTMLibPose(ROOT / "models", preset.replace("+tiles", ""), "cpu", 0.3)
        with ResourceSampler(0.5) as rs:
            for v in vids:
                cap = cv2.VideoCapture(v)
                counts, feats, lat, i = [], [], [], 0
                while True:
                    ok = cap.grab()
                    if not ok:
                        break
                    if i % a.step == 0:
                        ok, img = cap.retrieve()
                        if not ok:
                            break
                        t0 = time.perf_counter()
                        k, s = pose(img, tiles=tiles)
                        lat.append((time.perf_counter() - t0) * 1000)
                        n = 0
                        for kk, ss in zip(k, s):
                            pf = person_features(kk, ss, cfg, frame_hw=img.shape[:2])
                            if pf is None:
                                continue
                            n += 1
                            feats.append({"sw": pf.shoulder_width, "head_up": pf.head_up, "facing": pf.facing_front})
                        counts.append(n)
                    i += 1
                cap.release()
                clips[v][preset] = clip_stats(counts, feats, lat)
        res["resources"][preset] = rs.summary()
        print(preset, "done", flush=True)
    res.update(summarise(clips, a.presets))
    dump(res, out / "ouc_cge_summary.json")
    print(json.dumps({k: res[k] for k in ("presets", "preset_agreement")}, indent=1))


if __name__ == "__main__":
    main()
