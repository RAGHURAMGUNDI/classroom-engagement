"""Real indoor CCTV benchmark on CITIC-MTMC (CC BY-NC-SA 4.0; Carro-Lagoa et al., IoT 2023).

Five real surveillance cameras in a research building (Dahua 1280x720, AXIS 720x576, ieGeek 1920x1080),
re-timed by the authors to 25 fps and undistorted. The entrance hall is seen by TWO overlapping
cameras (HallWide: Dahua; HallSeg: AXIS), which is where fusion is tested. Ground truth: floor
position (metres) of each of the 2 participants per frame, interpolated between floor waypoints
the participants stepped on (so it is approximate between waypoints; matched within 1.0 m).
Only the 2 participants are annotated: anybody else who walks by is not, which counts against
precision. Calibration: camera intrinsics/extrinsics (HallWide, PC, PF) or an image->floor
homography (HallSeg, Showroom), from the dataset's Node*.json files.

    python benchmarks/citic.py infer --videos <dir with capture*/...> --meta <dataset repo> --step 5
    python benchmarks/citic.py evaluate --meta <dataset repo> --out results/citic
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from common import ResourceSampler, box_from_keypoints, dump, greedy_match, ground_point, hardware_report, prf  # noqa: E402
from wildtrack import View, apply_h, fuse_frame  # noqa: E402

CAMS = ["HallWide", "HallSeg", "PC", "PF", "Showroom"]
HALL = ["HallWide", "HallSeg"]


def camera_model(meta: Path, name: str):
    d = json.loads((meta / "map_config" / f"Node{name}.json").read_text())
    c = d["calibration"]
    if "homography" in c:
        Hi2g = np.array(c["homography"], float)
    else:
        K = np.array(c["intr_mtx"], float)
        M = np.array(c["R_t_mat"], float)
        Hg2i = K @ np.column_stack([M[:, 0], M[:, 1], M[:, 3]])
        Hi2g = np.linalg.inv(Hg2i)
    poly = np.array(d.get("visibility_polygon") or [], float)
    return {"name": name, "Hi2g": Hi2g / Hi2g[2, 2], "size": (d["image"]["width"], d["image"]["height"]), "poly": poly}


def in_poly(pt, poly):
    if len(poly) < 3:
        return True
    x, y = pt
    inside = False
    j = len(poly) - 1
    for i in range(len(poly)):
        xi, yi = poly[i]; xj, yj = poly[j]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi:
            inside = not inside
        j = i
    return inside


def find_video(videos: Path, capture: int, cam: str):
    pats = [f"**/capture{capture}/**/*{cam}*", f"**/capture{capture}*{cam}*", f"**/*capture{capture}*/**/*{cam}*"]
    for p in pats:
        hits = [h for h in glob.glob(str(videos / p), recursive=True) if Path(h).suffix.lower() in (".mp4", ".mkv", ".avi", ".mov")]
        if hits:
            return Path(sorted(hits)[0])
    return None


def load_gt(meta: Path, capture: int):
    a = np.loadtxt(meta / f"capture{capture}_gt.mot.txt", delimiter=",")
    out = {}
    for row in a:
        out.setdefault(int(row[0]), []).append((float(row[7]), float(row[8])))
    return out


def cmd_infer(a):
    import cv2
    from ceapp.pose import RTMLibPose
    videos, meta, cache = Path(a.videos), Path(a.meta), Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    dump(hardware_report(), cache / "hardware.json")
    found = {}
    for cap in a.captures:
        for cam in CAMS:
            v = find_video(videos, cap, cam)
            found[f"capture{cap}/{cam}"] = str(v) if v else None
    print(json.dumps(found, indent=1))
    dump(found, cache / "videos_found.json")
    for preset in a.presets:
        tiles = preset.endswith("+tiles")
        pose = RTMLibPose(ROOT / "models", preset.replace("+tiles", ""), "cpu", 0.3)
        recs = []
        t0 = time.perf_counter()
        with ResourceSampler(0.5) as rs:
            for key, path in found.items():
                if not path:
                    continue
                cap_i, cam = int(key.split("/")[0][-1]), key.split("/")[1]
                if cam not in a.cams:
                    continue
                vc = cv2.VideoCapture(path)
                fps = vc.get(cv2.CAP_PROP_FPS) or 25.0
                i = 0
                while True:
                    ok = vc.grab()
                    if not ok:
                        break
                    if i % a.step == 0 and (not a.max_frames or i < a.max_frames):
                        ok, img = vc.retrieve()
                        if not ok:
                            break
                        t1 = time.perf_counter()
                        k, s = pose(img, tiles=tiles)
                        lat = (time.perf_counter() - t1) * 1000
                        ppl = []
                        for kk, ss in zip(k, s):
                            b = box_from_keypoints(kk, ss)
                            if b is not None:
                                ppl.append({"foot": [round(v, 1) for v in ground_point(kk, ss, b)],
                                            "h": round(b[3] - b[1], 1), "score": round(float(ss.mean()), 3)})
                        recs.append({"capture": cap_i, "cam": cam, "frame": i, "latency_ms": round(lat, 1), "people": ppl,
                                     "shape": list(img.shape[:2])})
                        del img
                    i += 1
                    if a.max_frames and i >= a.max_frames:
                        break
                print(f"[{preset}] {key}: {i} frames read at {fps} fps", flush=True)
        dump({"preset": preset, "step": a.step, "wall_s": time.perf_counter() - t0, "resources": rs.summary(),
              "records": recs}, cache / f"detections_{preset.replace('+', '_')}.json")


def cmd_evaluate(a):
    meta, cache, out = Path(a.meta), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    models = {c: camera_model(meta, c) for c in CAMS}
    res = {"hardware": json.loads((cache / "hardware.json").read_text()),
           "videos_found": json.loads((cache / "videos_found.json").read_text()), "presets": {}}
    for f in sorted(cache.glob("detections_*.json")):
        D = json.loads(f.read_text())
        preset = D["preset"]
        recs = D["records"]
        lat = np.array([r["latency_ms"] for r in recs]) if recs else np.zeros(1)
        R = {"images": len(recs), "resources": D["resources"],
             "latency_ms": {"mean": round(float(lat.mean()), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
             "latency_ms_by_camera": {c: round(float(np.mean([r["latency_ms"] for r in recs if r["cam"] == c])), 1)
                                      for c in CAMS if any(r["cam"] == c for r in recs)}}
        by = {(r["capture"], r["cam"], r["frame"]): r for r in recs}
        captures = sorted({r["capture"] for r in recs})
        gts = {c: load_gt(meta, c) for c in captures}

        def views_at(cap, fr, cam, offset=0):
            r = by.get((cap, cam, fr))
            if r is None:
                return None
            m = models[cam]
            vv = []
            from ceapp.research.fusion import homography_jacobian
            for p in r["people"]:
                g = apply_h(m["Hi2g"], [p["foot"]])[0]
                J = homography_jacobian(m["Hi2g"], p["foot"])
                vv.append(View(g, 5.0 ** 2 * (J @ J.T) + 0.25 ** 2 * np.eye(2), CAMS.index(cam), p["score"]))
            return vv

        # Frame alignment check: GT frame index vs video frame index (search an offset, report it).
        best = None
        for off in range(-50, 51, 5):
            d = []
            for (cap, cam, fr), r in list(by.items())[::4]:
                g = gts[cap].get(fr + off, [])
                vv = views_at(cap, fr, cam)
                if not g or not vv:
                    continue
                pts = [v.room for v in vv if in_poly(v.room, models[cam]["poly"])]
                if pts:
                    d += list(np.min(np.linalg.norm(np.asarray(pts)[:, None] - np.asarray(g)[None], axis=2), axis=1))
            if d and (best is None or np.median(d) < best[1]):
                best = (off, float(np.median(d)), len(d))
        off = best[0] if best else 0
        R["frame_offset_check"] = {"offset_frames": off, "median_residual_m": round(best[1], 3) if best else None,
                                   "n": best[2] if best else 0}

        def evaluate(cams_used, region_cams, r=1.0):
            tp = fp = fn = 0
            ce = []
            frames = 0
            for cap in captures:
                for fr in sorted({k[2] for k in by if k[0] == cap}):
                    vs = {CAMS.index(c): views_at(cap, fr, c) for c in cams_used}
                    if any(v is None for v in vs.values()):
                        continue
                    frames += 1
                    region = lambda p: any(in_poly(p, models[c]["poly"]) for c in region_cams)
                    g = [p for p in gts[cap].get(fr + off, []) if region(p)]
                    pred = [p for p in fuse_frame(vs, [CAMS.index(c) for c in cams_used]) if region(p)]
                    P, G = np.asarray(pred).reshape(-1, 2), np.asarray(g).reshape(-1, 2)
                    Dm = np.linalg.norm(P[:, None] - G[None], axis=2) if len(P) and len(G) else np.zeros((len(P), len(G)))
                    m = greedy_match(Dm, r, larger_is_better=False)
                    tp += len(m); fp += len(P) - len(m); fn += len(G) - len(m)
                    ce.append(len(P) - len(G))
            x = prf(tp, fp, fn)
            ce = np.asarray(ce) if ce else np.zeros(1)
            x.update({"frames": frames, "count_mae": round(float(np.abs(ce).mean()), 3),
                      "count_rmse": round(float(np.sqrt((ce ** 2).mean())), 3)})
            return x

        hall = [c for c in HALL if any(r["cam"] == c for r in recs)]
        R["single_camera_own_view"] = {c: evaluate([c], [c]) for c in CAMS if any(r["cam"] == c for r in recs)}
        if len(hall) == 2:
            R["hall_region"] = {"HallWide only": evaluate(["HallWide"], HALL), "HallSeg only": evaluate(["HallSeg"], HALL),
                                "HallWide + HallSeg fused": evaluate(HALL, HALL)}
        res["presets"][preset] = R
        print(preset, json.dumps({k: R.get(k) for k in ("frame_offset_check", "hall_region")}, indent=1))
    dump(res, out / "citic_results.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--videos", required=True); i.add_argument("--meta", required=True)
    i.add_argument("--cache", default="bench_cache/citic"); i.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"])
    i.add_argument("--captures", nargs="+", type=int, default=[1]); i.add_argument("--cams", nargs="+", default=CAMS)
    i.add_argument("--step", type=int, default=5); i.add_argument("--max-frames", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("--meta", required=True); e.add_argument("--cache", default="bench_cache/citic"); e.add_argument("--out", default="results/citic")
    a = ap.parse_args()
    {"infer": cmd_infer, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
