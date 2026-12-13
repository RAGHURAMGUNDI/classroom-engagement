"""Real-footage multi-camera benchmark on the EPFL "Laboratory" 6-person sequence: indoor, adults,
4 synchronised cameras (360x288, 25 fps, 2955 frames), a ground-plane homography per camera and the
floor-grid cell of each person in every frame (gt_lab_6p.txt). Research use permitted by CVLab-EPFL.

    python benchmarks/epfl_lab.py infer --root data/epfl_lab --presets lightweight balanced crowded --step 5
    python benchmarks/epfl_lab.py evaluate --root data/epfl_lab --out results/epfl_lab

The ground-truth file gives a grid cell per person per frame (-1 = not present). The file does not
document the grid convention, so `evaluate` tries the plausible conventions (index order, cell
size, homography direction) and keeps the one under which single-camera detections land closest to
the ground truth; the chosen convention and its residual are reported. If no convention gives a
median residual under 0.5 m, accuracy is NOT reported (only speed and counts).
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from common import ResourceSampler, box_from_keypoints, dump, ground_point, hardware_report, prf  # noqa: E402
from wildtrack import View, apply_h, fuse_frame  # noqa: E402

NCAM = 4


def load_homographies(root: Path):
    txt = (root / "calibration-6p.txt").read_text()
    blocks = re.split(r"#\s*Camera\s+\d+", txt)[1:]
    Hs = []
    for b in blocks:
        g = b.split("Ground plane homography")[1].split("#")[0]
        nums = [float(v) for v in re.findall(r"[-+]?\d*\.\d+(?:[eE][-+]?\d+)?|[-+]?\d+", g)][:9]
        Hs.append(np.array(nums).reshape(3, 3))
    return Hs


def load_gt(root: Path):
    lines = (root / "gt_lab_6p.txt").read_text().split("\n")
    head = lines[1].split()
    nframes, npers, gw, gh = int(head[0]), int(head[1]), int(head[2]), int(head[3])
    # header: frames, persons, grid width, grid height, annotation interval, first, last annotated frame
    interval = int(head[4]) if len(head) > 4 else 1
    first = int(head[5]) if len(head) > 5 else 0
    last = int(head[6]) if len(head) > 6 else nframes - 1
    rows = []
    for ln in lines[2:2 + nframes]:
        v = [int(x) for x in ln.split()]
        rows.append(v + [-1] * (npers - len(v)))
    annotated = [f for f in range(first, min(last, len(rows) - 1) + 1, max(interval, 1))]
    on = np.mean([any(v >= 0 for v in rows[f]) for f in annotated]) if annotated else 0
    off = np.mean([any(v >= 0 for v in rows[f]) for f in range(len(rows)) if f not in set(annotated)] or [0])
    return {"frames": nframes, "persons": npers, "grid": (gw, gh), "interval": interval, "annotated": annotated,
            "share_frames_with_people_annotated": round(float(on), 3), "share_frames_with_people_other": round(float(off), 3),
            "rows": rows}


# ---------------------------------------------------------------- inference

def cmd_infer(a):
    import cv2
    from ceapp.pose import RTMLibPose
    root, out = Path(a.root), Path(a.cache)
    out.mkdir(parents=True, exist_ok=True)
    dump(hardware_report(), out / "hardware.json")
    caps = [cv2.VideoCapture(str(root / f"6p-c{c}.avi")) for c in range(NCAM)]
    frames_img = {c: [] for c in range(NCAM)}
    idx = 0
    while True:
        oks = []
        for c in range(NCAM):
            ok, fr = caps[c].read()
            oks.append(ok)
            if ok and idx % a.step == 0:
                frames_img[c].append((idx, fr))
        if not all(oks):
            break
        idx += 1
    for preset in a.presets:
        pose = RTMLibPose(ROOT / "models", preset, "cpu", 0.3)
        for _ in range(3):
            pose(np.zeros((288, 360, 3), np.uint8))
        recs = []
        t0 = time.perf_counter()
        with ResourceSampler(0.5) as rs:
            for c in range(NCAM):
                for fi, img in frames_img[c]:
                    t1 = time.perf_counter()
                    k, s = pose(img)
                    lat = (time.perf_counter() - t1) * 1000
                    ppl = []
                    for kk, ss in zip(k, s):
                        b = box_from_keypoints(kk, ss)
                        if b is not None:
                            ppl.append({"box": [round(v, 1) for v in b], "foot": [round(v, 1) for v in ground_point(kk, ss, b)],
                                        "score": round(float(ss.mean()), 3)})
                    recs.append({"frame": fi, "cam": c, "latency_ms": round(lat, 1), "people": ppl})
        wall = time.perf_counter() - t0
        dump({"preset": preset, "step": a.step, "wall_s": wall, "resources": rs.summary(), "records": recs},
             out / f"detections_{preset}.json")
        print(f"{preset}: {len(recs)} images, mean {np.mean([r['latency_ms'] for r in recs]):.0f} ms", flush=True)


# ---------------------------------------------------------------- evaluation

def gt_positions(gt, conv):
    gw, gh = gt["grid"]
    order, cell_scale, half = conv["order"], conv["cell"], conv["half"]
    out = []
    for row in gt["rows"]:
        pts = []
        for v in row:
            if v < 0:
                continue
            ix, iy = (v % gw, v // gw) if order == "row" else (v // gh, v % gh)
            pts.append(((ix + half) * cell_scale, (iy + half) * cell_scale))   # cm
        out.append(pts)
    return out


def nearest_residual(pred, gt_pts):
    if not pred or not gt_pts:
        return []
    P, G = np.asarray(pred), np.asarray(gt_pts)
    D = np.linalg.norm(P[:, None] - G[None], axis=2)
    return list(D.min(1))


def count_only(Hs, gt, by, frames):
    """Head-count accuracy when the ground-truth grid convention cannot be confirmed. Needs only
    (1) how many people the ground truth says are present in each frame and (2) one shared floor
    coordinate system for all cameras, which the dataset's homographies provide. Fusion gating is
    unit-free (Mahalanobis distance from pixel error propagated through each homography)."""
    from ceapp.research.fusion import homography_jacobian
    present = [sum(1 for v in row if v >= 0) for row in gt["rows"]]
    frames = [f for f in frames if f in set(gt["annotated"])]

    def views_for(direction, sigma=4.0):
        out = {}
        for fr in frames:
            out[fr] = {}
            for c in range(NCAM):
                r = by.get((fr, c))
                if r is None:
                    continue
                H = Hs[c] if direction == "img2ground" else np.linalg.inv(Hs[c])
                vv = []
                for p in r["people"]:
                    g = apply_h(H, [p["foot"]])[0]
                    J = homography_jacobian(H, p["foot"])
                    vv.append(View(g, sigma ** 2 * (J @ J.T) + 1e-9 * np.eye(2), c, p["score"]))
                out[fr][c] = vv
        return out

    # direction: the one under which different cameras put the same people close together (scale-free)
    best = None
    for direction in ("img2ground", "ground2img"):
        V = views_for(direction)
        ratios = []
        for fr in frames[::5]:
            a, b = V[fr].get(0, []), V[fr].get(1, [])
            allp = [v.room for vv in V[fr].values() for v in vv]
            if len(a) and len(b) and len(allp) > 2:
                A, B = np.asarray([v.room for v in a]), np.asarray([v.room for v in b])
                P = np.asarray(allp)
                spread = np.median(np.linalg.norm(P[:, None] - P[None], axis=2)) + 1e-9
                ratios.append(np.median(np.min(np.linalg.norm(A[:, None] - B[None], axis=2), axis=1)) / spread)
        if ratios and np.all(np.isfinite(ratios)) and (best is None or np.median(ratios) < best[1]):
            best = (direction, float(np.median(ratios)), V)
    direction, ratio, V = best
    out = {"homography_direction": direction, "cross_camera_consistency": round(ratio, 3), "by_cameras": {}}
    for k in range(1, NCAM + 1):
        maes, rmses, biases = [], [], []
        for sub in itertools.combinations(range(NCAM), k):
            err = []
            for fr in frames:
                if any(c not in V[fr] for c in sub):
                    continue
                n = len(fuse_frame(V[fr], list(sub)))
                err.append(n - present[fr])
            e = np.asarray(err, float)
            maes.append(np.abs(e).mean()); rmses.append(np.sqrt((e ** 2).mean())); biases.append(e.mean())
        out["by_cameras"][k] = {"count_mae_mean": round(float(np.mean(maes)), 3), "count_mae_min": round(float(np.min(maes)), 3),
                                "count_mae_max": round(float(np.max(maes)), 3), "count_rmse_mean": round(float(np.mean(rmses)), 3),
                                "count_bias_mean": round(float(np.mean(biases)), 3)}
    out["mean_people_present"] = round(float(np.mean([present[f] for f in frames])), 2)
    # Sensitivity of fused counting to the assumed foot-point pixel error (the fusion gate).
    # Reported as a sensitivity analysis, NOT used to pick a "best" setting on this data.
    out["gate_sensitivity_all_cameras"] = {}
    for sigma in (2.0, 4.0, 8.0, 16.0, 32.0):
        Vs = views_for(direction, sigma)
        err = [len(fuse_frame(Vs[fr], list(range(NCAM)))) - present[fr] for fr in frames if all(c in Vs[fr] for c in range(NCAM))]
        e = np.asarray(err, float)
        single = []
        for c in range(NCAM):
            ec = np.asarray([len(Vs[fr].get(c, [])) - present[fr] for fr in frames], float)
            single.append(np.abs(ec).mean())
        out["gate_sensitivity_all_cameras"][sigma] = {"count_mae": round(float(np.abs(e).mean()), 3),
                                                      "count_bias": round(float(e.mean()), 3),
                                                      "best_single_camera_mae": round(float(min(single)), 3)}
    return out


def cmd_evaluate(a):
    root, cache, out = Path(a.root), Path(a.cache), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Hs = load_homographies(root)
    gt = load_gt(root)
    results = {"hardware": json.loads((cache / "hardware.json").read_text()),
               "gt_header": {k: gt[k] for k in ("frames", "persons", "grid", "interval", "share_frames_with_people_annotated", "share_frames_with_people_other")}, "presets": {}}
    det_files = sorted(cache.glob("detections_*.json"))
    # ---- convention search on the first preset's detections (units: ground-plane units of H)
    D0 = json.loads(det_files[0].read_text())
    annotated = set(gt["annotated"])
    convs = []
    for direction, order, half in itertools.product(("img2ground", "ground2img"), ("row", "col"), (0.0, 0.5)):
        for cell_cm in (10.0, 12.5, 20.0, 25.0, 30.0):
            convs.append({"direction": direction, "order": order, "half": half, "cell": cell_cm})
    best = None
    recs0 = [r for r in D0["records"] if r["frame"] in annotated]
    for conv in convs:
        G = gt_positions(gt, conv)                   # in cm (cell size in cm); homography assumed in cm
        res = []
        for r in recs0:
            H = Hs[r["cam"]] if conv["direction"] == "img2ground" else np.linalg.inv(Hs[r["cam"]])
            pred = [apply_h(H, [p["foot"]])[0] for p in r["people"]]
            res += nearest_residual(pred, G[r["frame"]])
        if res:
            med = float(np.median(res))
            if best is None or med < best[0]:
                best = (med, conv, med)
    conv = best[1]
    unit_to_m = 0.01
    resid_m = best[2] * unit_to_m
    results["gt_convention"] = {**conv, "median_residual_m": round(resid_m, 3), "unit_to_m": unit_to_m}
    print("chosen GT convention:", results["gt_convention"])
    accuracy_ok = resid_m < 0.5
    results["accuracy_reported"] = accuracy_ok
    G = [[(x * unit_to_m, y * unit_to_m) for x, y in pts] for pts in gt_positions(gt, conv)]
    Hg = [(Hs[c] if conv["direction"] == "img2ground" else np.linalg.inv(Hs[c])) for c in range(NCAM)]
    S = np.diag([unit_to_m, unit_to_m, 1.0])
    Hm = [S @ H for H in Hg]                                     # image -> ground in metres

    def in_fov(c, xy):
        u, v = apply_h(np.linalg.inv(Hm[c]), [xy])[0]
        return 0 <= u < 360 and 0 <= v < 288

    for f in det_files:
        D = json.loads(f.read_text())
        preset = D["preset"]
        recs = D["records"]
        by = {(r["frame"], r["cam"]): r for r in recs}
        frames = sorted({r["frame"] for r in recs} & annotated)
        lat = np.array([r["latency_ms"] for r in recs])
        R = {"images": len(recs), "resources": D["resources"],
             "latency_ms": {"mean": round(float(lat.mean()), 1), "p95": round(float(np.percentile(lat, 95)), 1)},
             "images_per_s": round(1000 / float(lat.mean()), 1)}
        if accuracy_ok:
            from ceapp.research.fusion import homography_jacobian
            views = {}
            for fr in frames:
                views[fr] = {}
                for c in range(NCAM):
                    r = by.get((fr, c))
                    if r is None:
                        continue
                    vv = []
                    for p in r["people"]:
                        g = apply_h(Hm[c], [p["foot"]])[0]
                        J = homography_jacobian(Hm[c], p["foot"])
                        vv.append(View(g, 3.0 ** 2 * (J @ J.T) + 0.15 ** 2 * np.eye(2), c, p["score"]))
                    views[fr][c] = vv

            def run(subset, r=0.5, src=None):
                tp = fp = fn = dup = 0
                ce = []
                for fr in frames:
                    vv = (src or views)[fr]
                    if any(c not in vv for c in subset):
                        continue
                    pred = fuse_frame(vv, list(subset))
                    g = G[fr]
                    if not g and not pred:
                        continue
                    P, Gt = np.asarray(pred).reshape(-1, 2), np.asarray(g).reshape(-1, 2)
                    Dm = np.linalg.norm(P[:, None] - Gt[None], axis=2) if len(P) and len(Gt) else np.zeros((len(P), len(Gt)))
                    from common import greedy_match
                    m = greedy_match(Dm, r, larger_is_better=False)
                    mp = {i for i, _ in m}
                    tp += len(m); fp += len(P) - len(m); fn += len(Gt) - len(m)
                    dup += sum(1 for i in range(len(P)) if i not in mp and len(Gt) and (Dm[i] <= r).any())
                    ce.append(len(P) - len(Gt))
                x = prf(tp, fp, fn)
                ce = np.asarray(ce) if ce else np.zeros(1)
                x.update({"moda": round(1 - (fn + fp) / max(tp + fn, 1), 4), "duplicates_per_100_gt": round(100 * dup / max(tp + fn, 1), 2),
                          "count_mae": round(float(np.abs(ce).mean()), 2), "count_rmse": round(float(np.sqrt((ce ** 2).mean())), 2)})
                return x

            byk = {}
            for k in range(1, NCAM + 1):
                rs = {s: run(s) for s in itertools.combinations(range(NCAM), k)}
                byk[k] = {m: {"mean": round(float(np.mean([v[m] for v in rs.values()])), 4),
                              "min": round(float(np.min([v[m] for v in rs.values()])), 4),
                              "max": round(float(np.max([v[m] for v in rs.values()])), 4)}
                          for m in ("precision", "recall", "f1", "moda", "count_mae", "count_rmse", "duplicates_per_100_gt")}
                if k == 1:
                    byk[k]["per_camera"] = {f"cam{s[0]}": v for s, v in rs.items()}
            R["ground_plane_by_cameras"] = byk
            R["fused_all_r0.5"] = run(tuple(range(NCAM)))
            R["fused_all_r0.75"] = run(tuple(range(NCAM)), r=0.75)
            R["camera_unavailable"] = {f"without cam{c}": run(tuple(x for x in range(NCAM) if x != c)) for c in range(NCAM)}
            # Recovery: GT people inside camera c's field of view but missed by c alone, found by fusing all.
            rec = {}
            for c in range(NCAM):
                missed = recovered = 0
                for fr in frames:
                    if c not in views[fr]:
                        continue
                    g = G[fr]
                    single = [v.room for v in views[fr][c]]
                    fused = fuse_frame(views[fr], list(range(NCAM)))
                    for xy in g:
                        if not in_fov(c, xy):
                            continue
                        if not single or np.min(np.linalg.norm(np.asarray(single) - xy, axis=1)) > 0.5:
                            missed += 1
                            recovered += int(bool(fused) and np.min(np.linalg.norm(np.asarray(fused) - xy, axis=1)) <= 0.5)
                rec[f"cam{c}"] = {"missed_in_view": missed, "recovered": recovered,
                                  "recovery_rate": round(recovered / missed, 4) if missed else None}
            R["occlusion_recovery"] = rec
        if not accuracy_ok:
            R["count_only"] = count_only(Hs, gt, by, frames)
        results["presets"][preset] = R
        print(preset, {k: R.get(k) for k in ("latency_ms", "fused_all_r0.5", "count_only")})
    dump(results, out / "epfl_lab_results.json")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("infer"); i.add_argument("--root", required=True); i.add_argument("--cache", default="bench_cache/epfl_lab")
    i.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"]); i.add_argument("--step", type=int, default=25)
    e = sub.add_parser("evaluate"); e.add_argument("--root", required=True); e.add_argument("--cache", default="bench_cache/epfl_lab")
    e.add_argument("--out", default="results/epfl_lab")
    a = ap.parse_args()
    {"infer": cmd_infer, "evaluate": cmd_evaluate}[a.cmd](a)


if __name__ == "__main__":
    main()
