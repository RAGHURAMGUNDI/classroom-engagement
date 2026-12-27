"""Real-footage multi-camera benchmark on WILDTRACK (7 synchronised, calibrated HD cameras,
400 annotated frames with ground-plane positions and per-view boxes).

    python benchmarks/wildtrack.py infer --root data/wildtrack --presets lightweight balanced crowded --step 2
    python benchmarks/wildtrack.py evaluate --root data/wildtrack --out results/wildtrack

`infer` runs the REAL pretrained models (YOLOX + RTMPose, or RTMO) through the app's own pose
backend (ceapp.pose.RTMLibPose) on every selected frame of every camera, and stores per-image
latency and, per detected person, the keypoint box, the floor point in pixels and the mean
keypoint score (detections cache; kept out of Git). `evaluate` computes all metrics and charts
from that cache with the app's own fusion code (ceapp.research.fusion.fuse).

Footage: outdoor plaza at ETH Zurich, adult pedestrians, standing/walking. It is NOT a classroom:
people stand (the app's seated floor-point rule is replaced by the ankle point), and the camera
geometry differs from a lecture hall. See docs/REAL_WORLD_MULTICAMERA_BENCHMARK.md.
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from common import (ResourceSampler, box_from_keypoints, dump, greedy_match, ground_point,  # noqa: E402
                    hardware_report, iou, prf)

CAM_NAMES = ["CVLab1", "CVLab2", "CVLab3", "CVLab4", "IDIAP1", "IDIAP2", "IDIAP3"]
# Annotated area: 480 x 1440 grid of 2.5 cm cells starting at (-300, -900) cm.
AREA = (-3.0, -9.0, 9.0, 27.0)            # x0, y0, x1, y1 in metres
IMG_W, IMG_H = 1920, 1080


# ---------------------------------------------------------------- dataset

def pos_to_xy(pid: int):
    return (-300 + 2.5 * (pid % 480)) / 100.0, (-900 + 2.5 * (pid // 480)) / 100.0


def _xml_numbers(text: str, tag: str):
    m = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", text, re.S)
    if not m:
        return None
    inner = m.group(1)
    d = re.search(r"<data>(.*?)</data>", inner, re.S)
    return np.array([float(v) for v in re.findall(r"[-+0-9.eE]+", d.group(1) if d else inner)])


def load_calibration(root: Path):
    """Returns per camera: K (3x3), R, t (metres), H_ground->img (3x3), H_img->ground, centre."""
    import cv2
    cams = []
    for name in CAM_NAMES:
        intr = Path(glob.glob(str(root / "calibrations" / "intrinsic_zero" / f"intr_{name}.xml"))[0]).read_text()
        extr = Path(glob.glob(str(root / "calibrations" / "extrinsic" / f"extr_{name}.xml"))[0]).read_text()
        K = _xml_numbers(intr, "camera_matrix").reshape(3, 3)
        rvec = _xml_numbers(extr, "rvec")
        tvec = _xml_numbers(extr, "tvec") / 100.0              # cm -> m
        R, _ = cv2.Rodrigues(rvec.reshape(3, 1))
        Hg2i = K @ np.column_stack([R[:, 0], R[:, 1], tvec])
        Hg2i = Hg2i / Hg2i[2, 2]
        cams.append({"name": name, "K": K, "R": R, "t": tvec, "Hg2i": Hg2i, "Hi2g": np.linalg.inv(Hg2i),
                     "centre": (-R.T @ tvec)})
    return cams


def apply_h(H, pts):
    pts = np.atleast_2d(np.asarray(pts, float))
    v = np.column_stack([pts, np.ones(len(pts))]) @ H.T
    return v[:, :2] / v[:, 2:3]


def load_annotations(root: Path):
    out = {}
    for p in sorted((root / "annotations_positions").glob("*.json")):
        people = []
        for a in json.loads(p.read_text()):
            x, y = pos_to_xy(int(a["positionID"]))
            views = {}
            for v in a["views"]:
                if v["xmin"] != -1 and v["xmax"] != -1:
                    views[int(v["viewNum"])] = [float(v["xmin"]), float(v["ymin"]), float(v["xmax"]), float(v["ymax"])]
            people.append({"id": int(a["personID"]), "xy": (x, y), "views": views})
        out[p.stem] = people
    return out


def in_area(xy, margin=0.0):
    x, y = xy
    return AREA[0] - margin <= x < AREA[2] + margin and AREA[1] - margin <= y < AREA[3] + margin


# ---------------------------------------------------------------- inference

def cmd_infer(a):
    import cv2
    from ceapp.pose import RTMLibPose
    root = Path(a.root)
    frames = sorted(load_annotations(root))[::a.step][: a.max_frames or None]
    out_dir = Path(a.cache)
    out_dir.mkdir(parents=True, exist_ok=True)
    hw = hardware_report()
    dump(hw, out_dir / "hardware.json")
    for preset in a.presets:
        tiles = preset.endswith("+tiles")
        base = preset.replace("+tiles", "")
        pose = RTMLibPose(ROOT / "models", base, "cpu", 0.3)
        for _ in range(3):                                 # warm-up, not timed
            pose(np.zeros((IMG_H, IMG_W, 3), np.uint8), tiles=tiles)
        recs = []
        t_all = time.perf_counter()
        with ResourceSampler(0.5) as rs:
            for fr in frames:
                for c in range(7):
                    img = cv2.imread(str(root / "Image_subsets" / f"C{c + 1}" / f"{fr}.png"))
                    if img is None:
                        continue
                    t0 = time.perf_counter()
                    k, s = pose(img, tiles=tiles)
                    lat = (time.perf_counter() - t0) * 1000
                    people = []
                    for kk, ss in zip(k, s):
                        b = box_from_keypoints(kk, ss)
                        if b is None:
                            continue
                        people.append({"box": [round(v, 1) for v in b],
                                       "foot": [round(v, 1) for v in ground_point(kk, ss, b)],
                                       "score": round(float(ss.mean()), 3)})
                    recs.append({"frame": fr, "cam": c, "latency_ms": round(lat, 1), "people": people})
                    del img
                print(f"[{preset}] frame {fr}: {sum(len(r['people']) for r in recs[-7:])} detections, "
                      f"{np.mean([r['latency_ms'] for r in recs[-7:]]):.0f} ms/image", flush=True)
        wall = time.perf_counter() - t_all
        dump({"preset": preset, "frames": frames, "wall_s": wall, "resources": rs.summary(),
              "device_notes": pose.device_notes, "records": recs}, out_dir / f"detections_{preset.replace('+', '_')}.json")
        print(f"{preset}: {len(recs)} images in {wall:.0f} s", flush=True)


# ---------------------------------------------------------------- evaluation helpers

class View:
    """Minimal stand-in for PersonFeatures as used by ceapp.research.fusion.fuse."""

    def __init__(self, room, cov, cam, quality):
        self.room, self.room_cov, self.cam, self.quality = room, cov, cam, quality
        self.occlusion, self.n_views = 0.0, 1


def jacobian(H, pt):
    from ceapp.research.fusion import homography_jacobian
    return homography_jacobian(H, pt)


def to_views(people, cam, Hi2g, pixel_sigma=5.0, seat_sigma=0.15):
    out = []
    for p in people:
        g = apply_h(Hi2g, [p["foot"]])[0]
        J = jacobian(Hi2g, p["foot"])
        cov = pixel_sigma ** 2 * (J @ J.T) + seat_sigma ** 2 * np.eye(2)
        out.append(View(g, cov, cam, p["score"]))
    return out


def eval_ground(pred_xy, gt_xy, r):
    """Ground-plane matching within r metres. Predictions outside the annotated area are ignored
    (people outside it are not annotated). Returns tp, fp, fn, duplicates, matched gt indices."""
    pred = [p for p in pred_xy if in_area(p)]
    if not gt_xy:
        return 0, len(pred), 0, 0, set()
    G = np.asarray(gt_xy)
    if not pred:
        return 0, 0, len(G), 0, set()
    P = np.asarray(pred)
    D = np.linalg.norm(P[:, None, :] - G[None, :, :], axis=2)
    m = greedy_match(D, r, larger_is_better=False)
    mp = {i for i, _ in m}
    mg = {j for _, j in m}
    dup = sum(1 for i in range(len(P)) if i not in mp and (D[i] <= r).any())
    return len(m), len(P) - len(m), len(G) - len(m), dup, mg


def occluded_fraction(gt_people, cam, centre):
    """Per GT person visible in `cam`: share of their box covered by boxes of people nearer the camera."""
    vis = [(p, p["views"][cam]) for p in gt_people if cam in p["views"]]
    out = {}
    for p, b in vis:
        d = np.linalg.norm(np.asarray(p["xy"]) - centre[:2])
        cover = 0.0
        area = max((b[2] - b[0]) * (b[3] - b[1]), 1e-6)
        for q, bq in vis:
            if q is p or np.linalg.norm(np.asarray(q["xy"]) - centre[:2]) >= d:
                continue
            ix = max(0.0, min(b[2], bq[2]) - max(b[0], bq[0]))
            iy = max(0.0, min(b[3], bq[3]) - max(b[1], bq[1]))
            cover = max(cover, ix * iy / area)
        out[p["id"]] = cover
    return out


BANDS = [(0, 8, "near (<8 m)"), (8, 16, "middle (8-16 m)"), (16, 1e9, "far (>16 m)")]


def band_of(dist):
    for lo, hi, name in BANDS:
        if lo <= dist < hi:
            return name
    return BANDS[-1][2]


def fuse_frame(views_by_cam, cams_subset):
    from ceapp.research.fusion import fuse
    views = [views_by_cam[c] for c in cams_subset]
    if len(cams_subset) == 1:
        return [v.room for v in views[0]]
    import copy
    fused = fuse([[copy.copy(v) for v in vv] for vv in views], radius_m=0.5, main_cam=cams_subset[0])
    return [v.room for v in fused]


# ---------------------------------------------------------------- evaluation

def cmd_evaluate(a):
    root, cache, out = Path(a.root), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cams = load_calibration(root)
    ann = load_annotations(root)
    results = {"hardware": json.loads((cache / "hardware.json").read_text()), "presets": {}}

    # Calibration sanity check: GT floor position projected into each view vs GT box bottom centre.
    errs = []
    for fr, people in list(ann.items())[:50]:
        for p in people:
            for c, b in p["views"].items():
                u, v = apply_h(cams[c]["Hg2i"], [p["xy"]])[0]
                errs.append(np.hypot(u - (b[0] + b[2]) / 2, v - b[3]))
    results["calibration_check_px"] = {"median": round(float(np.median(errs)), 1),
                                       "p90": round(float(np.percentile(errs, 90)), 1), "n": len(errs)}
    print("calibration check (GT position -> image vs GT box foot), px:", results["calibration_check_px"])

    for det_file in sorted(cache.glob("detections_*.json")):
        D = json.loads(det_file.read_text())
        preset = D["preset"]
        recs = D["records"]
        frames = D["frames"]
        by = {(r["frame"], r["cam"]): r for r in recs}
        R = {"images": len(recs), "frames": len(frames), "wall_s": round(D["wall_s"], 1),
             "resources": D["resources"], "device_notes": D.get("device_notes")}
        lat = np.array([r["latency_ms"] for r in recs])
        npeople = np.array([len(r["people"]) for r in recs])
        R["latency_ms"] = {"mean": round(float(lat.mean()), 1), "median": round(float(np.median(lat)), 1),
                           "p95": round(float(np.percentile(lat, 95)), 1)}
        R["images_per_s"] = round(1000 / float(lat.mean()), 2)
        R["frames_7cam_per_s"] = round(1000 / (7 * float(lat.mean())), 3)
        # latency vs crowd size (detected people in the image)
        R["latency_vs_people"] = [[int(n), round(float(lat[npeople == n].mean()), 1), int((npeople == n).sum())]
                                  for n in sorted(set(npeople.tolist())) if (npeople == n).sum() >= 3]

        # ---- per-view (single camera) detection against GT boxes
        per_view = {thr: [0, 0, 0] for thr in (0.5, 0.3)}
        bands = {b[2]: [0, 0] for b in BANDS}                    # [found, total] at IoU 0.3
        occl = {"visible (<50% covered)": [0, 0], "heavily occluded (>=50% covered)": [0, 0]}
        trunc = [0, 0]                                           # truncated at the image border
        count_err, count_pairs = [], []
        missed_single = {}                                       # (frame, cam) -> GT ids missed
        for fr in frames:
            gt = ann[fr]
            for c in range(7):
                r = by.get((fr, c))
                if r is None:
                    continue
                cent = cams[c]["centre"]
                gtv = [p for p in gt if c in p["views"]]
                gboxes = [p["views"][c] for p in gtv]
                # keep predictions whose floor point lies in the annotated area (others: don't care)
                preds = [p for p in r["people"] if in_area(apply_h(cams[c]["Hi2g"], [p["foot"]])[0], 0.5)]
                M = np.array([[iou(p["box"], g) for g in gboxes] for p in preds]) if preds and gboxes else np.zeros((len(preds), len(gboxes)))
                for thr in per_view:
                    m = greedy_match(M, thr)
                    per_view[thr][0] += len(m); per_view[thr][1] += len(preds) - len(m); per_view[thr][2] += len(gboxes) - len(m)
                m3 = greedy_match(M, 0.3)
                found = {j for _, j in m3}
                cov = occluded_fraction(gtv, c, cent)
                miss = set()
                for j, p in enumerate(gtv):
                    d = float(np.linalg.norm(np.asarray(p["xy"]) - cent[:2]))
                    bands[band_of(d)][1] += 1
                    key = "heavily occluded (>=50% covered)" if cov.get(p["id"], 0) >= 0.5 else "visible (<50% covered)"
                    occl[key][1] += 1
                    b = p["views"][c]
                    edge = b[0] <= 2 or b[1] <= 2 or b[2] >= IMG_W - 2 or b[3] >= IMG_H - 2
                    trunc[1] += int(edge)
                    if j in found:
                        bands[band_of(d)][0] += 1
                        occl[key][0] += 1
                        trunc[0] += int(edge)
                    else:
                        miss.add(p["id"])
                missed_single[(fr, c)] = miss
                count_err.append(len(preds) - len(gtv))
                count_pairs.append((len(gtv), len(preds)))
        R["single_view"] = {f"iou_{thr}": prf(*v) for thr, v in per_view.items()}
        R["single_view"]["recall_by_distance_iou0.3"] = {k: round(v[0] / v[1], 4) if v[1] else None for k, v in bands.items()}
        R["single_view"]["n_by_distance"] = {k: v[1] for k, v in bands.items()}
        R["single_view"]["recall_by_occlusion_iou0.3"] = {k: round(v[0] / v[1], 4) if v[1] else None for k, v in occl.items()}
        R["single_view"]["n_by_occlusion"] = {k: v[1] for k, v in occl.items()}
        R["single_view"]["recall_truncated_iou0.3"] = round(trunc[0] / trunc[1], 4) if trunc[1] else None
        ce = np.array(count_err)
        R["single_view"]["count_mae"] = round(float(np.abs(ce).mean()), 2)
        R["single_view"]["count_rmse"] = round(float(np.sqrt((ce ** 2).mean())), 2)
        R["single_view"]["count_bias"] = round(float(ce.mean()), 2)
        R["single_view"]["mean_gt_per_view"] = round(float(np.mean([p[0] for p in count_pairs])), 1)

        # ---- ground plane: single cameras and fused subsets
        views = {fr: {c: to_views(by[(fr, c)]["people"], c, cams[c]["Hi2g"]) for c in range(7) if (fr, c) in by}
                 for fr in frames}

        def run_subset(subset, r=0.5, views_src=None, frames_sel=None):
            tp = fp = fn = dup = 0
            cerr = []
            for fr in (frames_sel or frames):
                vv = (views_src or views)[fr]
                if any(c not in vv for c in subset):
                    continue
                gt_xy = [p["xy"] for p in ann[fr]]
                pred = fuse_frame(vv, list(subset))
                t, f, n, d, _ = eval_ground(pred, gt_xy, r)
                tp += t; fp += f; fn += n; dup += d
                cerr.append(sum(1 for p in pred if in_area(p)) - len(gt_xy))
            res = prf(tp, fp, fn)
            ce = np.array(cerr) if cerr else np.zeros(1)
            res.update({"moda": round(1 - (fn + fp) / max(tp + fn, 1), 4), "duplicates": dup,
                        "duplicates_per_100_gt": round(100 * dup / max(tp + fn, 1), 2),
                        "count_mae": round(float(np.abs(ce).mean()), 2),
                        "count_rmse": round(float(np.sqrt((ce ** 2).mean())), 2),
                        "count_bias": round(float(ce.mean()), 2)})
            return res

        by_k = {}
        for k in range(1, 8):
            subs = list(itertools.combinations(range(7), k))
            rs = [run_subset(s) for s in subs]
            keys = ("precision", "recall", "f1", "moda", "count_mae", "count_rmse", "duplicates_per_100_gt")
            by_k[k] = {key: {"mean": round(float(np.mean([x[key] for x in rs])), 4),
                             "min": round(float(np.min([x[key] for x in rs])), 4),
                             "max": round(float(np.max([x[key] for x in rs])), 4)} for key in keys}
            by_k[k]["n_subsets"] = len(subs)
            if k == 1:
                by_k[k]["per_camera"] = {CAM_NAMES[s[0]]: x for s, x in zip(subs, rs)}
        R["ground_plane_by_cameras"] = by_k
        R["fused_all_r0.5"] = run_subset(tuple(range(7)))
        R["fused_all_r1.0"] = run_subset(tuple(range(7)), r=1.0)
        best1 = max(by_k[1]["per_camera"].items(), key=lambda kv: kv[1]["f1"])
        R["best_single_camera"] = {"camera": best1[0], **best1[1]}

        # GT coverage: share of GT people visible (annotated box) in at least one camera of the subset
        cov_k = {}
        for k in range(1, 8):
            vals = []
            for s in itertools.combinations(range(7), k):
                seen = tot = 0
                for fr in frames:
                    for p in ann[fr]:
                        tot += 1
                        seen += int(any(c in p["views"] for c in s))
                vals.append(seen / tot)
            cov_k[k] = {"mean": round(float(np.mean(vals)), 4), "min": round(float(np.min(vals)), 4),
                        "max": round(float(np.max(vals)), 4)}
        R["gt_coverage_by_cameras"] = cov_k

        # Occlusion recovery: GT people visible in camera c but missed by c, found by fusing all 7.
        rec = {}
        for c in range(7):
            missed = recovered = missed_occ = recovered_occ = 0
            for fr in frames:
                if (fr, c) not in missed_single:
                    continue
                gt = ann[fr]
                pred = fuse_frame(views[fr], list(range(7)))
                _, _, _, _, mg = eval_ground(pred, [p["xy"] for p in gt], 0.5)
                cov = occluded_fraction([p for p in gt if c in p["views"]], c, cams[c]["centre"])
                for j, p in enumerate(gt):
                    if p["id"] in missed_single[(fr, c)]:
                        missed += 1; recovered += int(j in mg)
                        if cov.get(p["id"], 0) >= 0.5:
                            missed_occ += 1; recovered_occ += int(j in mg)
            rec[CAM_NAMES[c]] = {"missed_by_camera": missed, "recovered_by_fusion": recovered,
                                 "recovery_rate": round(recovered / missed, 4) if missed else None,
                                 "missed_heavily_occluded": missed_occ,
                                 "recovery_rate_heavily_occluded": round(recovered_occ / missed_occ, 4) if missed_occ else None}
        R["occlusion_recovery"] = rec

        # One camera unavailable (all 7 minus one)
        R["camera_unavailable"] = {CAM_NAMES[c]: run_subset(tuple(x for x in range(7) if x != c)) for c in range(7)}

        # Calibration error: refit each camera's floor homography from 8 noisy image points
        rng = np.random.default_rng(0)
        from ceapp.research.fusion import homography_from_points
        calib = {}
        for sigma in (0, 2, 5, 10, 20, 40):
            reps = []
            for rep in range(3 if sigma else 1):
                H_noisy = []
                for c in range(7):
                    grid = [(x, y) for x in np.linspace(-2, 8, 4) for y in np.linspace(-8, 26, 6)]
                    img = apply_h(cams[c]["Hg2i"], grid)
                    ok = (img[:, 0] > 0) & (img[:, 0] < IMG_W) & (img[:, 1] > 0) & (img[:, 1] < IMG_H)
                    g, im = np.asarray(grid)[ok], img[ok]
                    if len(g) < 4:
                        H_noisy.append(cams[c]["Hi2g"]); continue
                    sel = rng.choice(len(g), size=min(8, len(g)), replace=False)
                    H_noisy.append(homography_from_points(im[sel] + rng.normal(0, sigma, (len(sel), 2)), g[sel]))
                vs = {fr: {c: to_views(by[(fr, c)]["people"], c, H_noisy[c], pixel_sigma=max(5.0, sigma))
                           for c in range(7) if (fr, c) in by} for fr in frames}
                reps.append(run_subset(tuple(range(7)), views_src=vs))
            calib[sigma] = {k: round(float(np.mean([x[k] for x in reps])), 4)
                            for k in ("precision", "recall", "f1", "moda", "duplicates_per_100_gt", "count_mae")}
        R["calibration_error_px"] = calib

        # Synchronisation error: cameras 4-7 use detections from a later annotated frame
        allf = sorted(ann)
        step_s = 0.5 * (allf.index(frames[1]) - allf.index(frames[0])) if len(frames) > 1 else 0.5
        sync = {}
        for shift in (0, 1, 2, 4):
            vs = {}
            for i, fr in enumerate(frames):
                if i + shift >= len(frames):
                    break
                vs[fr] = {c: views[fr if c < 3 else frames[i + shift]][c] for c in range(7)
                          if c in views[fr] and c in views[fr if c < 3 else frames[i + shift]]}
            sync[round(shift * step_s, 2)] = run_subset(tuple(range(7)), views_src=vs, frames_sel=list(vs))
        R["sync_offset_s"] = {k: {kk: v[kk] for kk in ("precision", "recall", "f1", "duplicates_per_100_gt", "count_mae")}
                              for k, v in sync.items()}

        # Count confusion (fused, all cameras): GT count vs predicted count per frame
        pairs = []
        for fr in frames:
            pred = [p for p in fuse_frame(views[fr], list(range(7))) if in_area(p)]
            pairs.append((len(ann[fr]), len(pred)))
        R["fused_count_pairs"] = pairs

        # Spatial maps (aggregate): per floor cell, GT count, found by best single camera, found by fusion
        cell = 1.5
        nx, ny = int((AREA[2] - AREA[0]) / cell), int((AREA[3] - AREA[1]) / cell)
        tot = np.zeros((ny, nx)); f_single = np.zeros((ny, nx)); f_fused = np.zeros((ny, nx))
        bc = CAM_NAMES.index(best1[0])
        for fr in frames:
            gt = ann[fr]
            gxy = [p["xy"] for p in gt]
            _, _, _, _, m1 = eval_ground(fuse_frame(views[fr], [bc]), gxy, 0.5)
            _, _, _, _, m7 = eval_ground(fuse_frame(views[fr], list(range(7))), gxy, 0.5)
            for j, (x, y) in enumerate(gxy):
                ix, iy = min(int((x - AREA[0]) / cell), nx - 1), min(int((y - AREA[1]) / cell), ny - 1)
                tot[iy, ix] += 1; f_single[iy, ix] += j in m1; f_fused[iy, ix] += j in m7
        R["spatial"] = {"cell_m": cell, "gt": tot.tolist(), "found_best_single": f_single.tolist(),
                        "found_fused": f_fused.tolist(), "best_single": best1[0]}
        results["presets"][preset] = R
        print(f"== {preset}: single-view F1@0.5 {R['single_view']['iou_0.5']['f1']}, "
              f"fused-7 ground F1 {R['fused_all_r0.5']['f1']}, best single ground F1 {R['best_single_camera']['f1']}")

    # Camera coverage map from calibration (cells seen by k cameras)
    cell = 0.5
    xs = np.arange(AREA[0] + cell / 2, AREA[2], cell); ys = np.arange(AREA[1] + cell / 2, AREA[3], cell)
    cov = np.zeros((len(ys), len(xs)), int)
    for c in cams:
        for iy, y in enumerate(ys):
            img = apply_h(c["Hg2i"], [(x, y) for x in xs])
            depth = (np.column_stack([xs, np.full(len(xs), y), np.zeros(len(xs))]) @ c["R"].T + c["t"])[:, 2]
            ok = (depth > 0) & (img[:, 0] >= 0) & (img[:, 0] < IMG_W) & (img[:, 1] >= 0) & (img[:, 1] < IMG_H)
            cov[iy] += ok
    results["coverage_map"] = {"cell_m": cell, "counts": cov.tolist(),
                               "share_by_k": {int(k): round(float((cov == k).mean()), 4) for k in range(8)},
                               "camera_positions": [c["centre"][:2].round(2).tolist() for c in cams]}
    dump(results, out / "wildtrack_results.json")
    print(f"Saved {out / 'wildtrack_results.json'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer")
    i.add_argument("--root", required=True); i.add_argument("--cache", default="bench_cache/wildtrack")
    i.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"])
    i.add_argument("--step", type=int, default=2); i.add_argument("--max-frames", type=int, default=0)
    e = sub.add_parser("evaluate")
    e.add_argument("--root", required=True); e.add_argument("--cache", default="bench_cache/wildtrack")
    e.add_argument("--out", default="results/wildtrack")
    a = ap.parse_args()
    {"infer": cmd_infer, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
