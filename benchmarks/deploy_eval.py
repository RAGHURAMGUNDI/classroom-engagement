"""Deployment evaluation for 1, 2 and 3 cameras (round 6), on REAL footage with REAL model detections.

For every 1-, 2- and 3-camera combination of a dataset, and every inference variant (preset, with or
without tiling), report precision, recall, F1, head-count error, occlusion recovery, coverage and
latency, on a HELD-OUT test split. All tuning uses the development split only:

  - per-camera minimum detection score      (maximises that camera's own dev F1)
  - per-camera position uncertainty         (RMS dev localisation residual of that camera)
  - per-camera fusion weight                (that camera's dev precision)
  - min_support for single-view detections  (maximises mean dev F1 over all 2- and 3-camera combos)

Splits: WILDTRACK = first / second half of the sequence in time (no frame of the test half is seen
during tuning); CITIC-MTMC = capture 1 (dev) / captures 2-3 (test).

    python benchmarks/deploy_eval.py --dataset wildtrack --root <WILDTRACK> --cache <dir> --out results/deploy_wt
    python benchmarks/deploy_eval.py --dataset citic --meta <CITIC repo> --cache <dir> --out results/deploy_citic
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from common import dump, greedy_match, prf  # noqa: E402
from wildtrack import View, apply_h  # noqa: E402

from ceapp.research.fusion import adaptive_fuse, fuse, homography_jacobian  # noqa: E402

FAR_M = 16.0


# ---------------------------------------------------------------- dataset adapters

def load_wildtrack(root, cache):
    import wildtrack as wt
    cams = wt.load_calibration(Path(root))
    ann = wt.load_annotations(Path(root))
    meta = []
    for c in cams:
        axis = c["R"][2]                                   # optical axis in world coordinates
        meta.append({"name": c["name"], "Hi2g": c["Hi2g"], "centre": c["centre"][:2], "height": float(-c["centre"][2])
                     if c["centre"][2] < 0 else float(c["centre"][2]), "axis": axis, "poly": None})
    variants = {}
    for f in sorted(Path(cache).glob("detections_*.json")):
        D = json.loads(f.read_text())
        frames = D["frames"]
        half = len(frames) // 2
        split = {fr: ("dev" if i < half else "test") for i, fr in enumerate(frames)}
        by = {(r["frame"], r["cam"]): r for r in D["records"]}
        F = []
        for fr in frames:
            gt = [{"xy": np.asarray(p["xy"]), "views": p["views"]} for p in ann[fr]]
            occ = {}
            for c in range(7):
                o = wt.occluded_fraction(ann[fr], c, cams[c]["centre"])
                occ[c] = o
            for p, a in zip(gt, ann[fr]):
                p["occl"] = {c: occ[c].get(a["id"], None) for c in range(7)}
            F.append({"split": split[fr], "gt": gt,
                      "dets": {c: by[(fr, c)]["people"] for c in range(7) if (fr, c) in by}})
        lat = {c: float(np.mean([r["latency_ms"] for r in D["records"] if r["cam"] == c])) for c in range(7)}
        variants[D["preset"]] = {"frames": F, "latency_ms": lat, "resources": D.get("resources")}
    region = lambda xy: wt.in_area(xy)
    return {"name": "WILDTRACK", "cams": meta, "variants": variants, "radius": 0.5, "region": region,
            "in_view": lambda p, c: c in p["views"]}


def load_citic(meta_dir, cache):
    import citic as ct
    models = {c: ct.camera_model(Path(meta_dir), c) for c in ct.HALL}
    meta = []
    for c in ct.HALL:
        d = json.loads((Path(meta_dir) / "map_config" / f"Node{c}.json").read_text())
        meta.append({"name": c, "Hi2g": models[c]["Hi2g"], "centre": np.asarray(d["position"][:2], float),
                     "height": float(d["position"][2]), "axis": None, "poly": models[c]["poly"]})
    variants = {}
    for f in sorted(Path(cache).glob("detections_*.json")):
        D = json.loads(f.read_text())
        by = {(r["capture"], r["cam"], r["frame"]): r for r in D["records"] if r["cam"] in ct.HALL}
        keys = sorted({(k[0], k[2]) for k in by})
        gts = {cap: ct.load_gt(Path(meta_dir), cap) for cap in sorted({k[0] for k in keys})}
        F = []
        for cap, fr in keys:
            if not all((cap, c, fr) in by for c in ct.HALL):
                continue
            gt = [{"xy": np.asarray(xy), "views": {}, "occl": {}} for xy in gts[cap].get(fr, [])]
            F.append({"split": "dev" if cap == 1 else "test", "gt": gt,
                      "dets": {i: by[(cap, c, fr)]["people"] for i, c in enumerate(ct.HALL)}})
        lat = {i: float(np.mean([r["latency_ms"] for r in D["records"] if r["cam"] == c])) for i, c in enumerate(ct.HALL)}
        variants[D["preset"]] = {"frames": F, "latency_ms": lat, "resources": D.get("resources")}
    polys = [m["poly"] for m in meta]
    region = lambda xy: any(ct.in_poly(xy, p) for p in polys)
    return {"name": "CITIC-MTMC hall", "cams": meta, "variants": variants, "radius": 1.0, "region": region,
            "in_view": lambda p, c: ct.in_poly(p["xy"], polys[c])}


# ---------------------------------------------------------------- core

def views_for(frame, cams, subset, params):
    out = []
    for c in subset:
        vv = []
        for p in frame["dets"].get(c, []):
            H = cams[c]["Hi2g"]
            g = apply_h(H, [p["foot"]])[0]
            J = homography_jacobian(H, p["foot"])
            sig = params["pixel_sigma"]
            seat = params["seat_sigma"].get(c, 0.15) if isinstance(params["seat_sigma"], dict) else params["seat_sigma"]
            vv.append(View(g, sig ** 2 * (J @ J.T) + seat ** 2 * np.eye(2), c, p["score"]))
        out.append(vv)
    return out


def fused_positions(frame, D, subset, params):
    views = views_for(frame, D["cams"], subset, params)
    # cameras are re-indexed 0..k-1 inside fuse(); keep the dataset camera id on each view
    if params.get("adaptive"):
        w = [params["weight"].get(c, 1.0) for c in subset]
        ms = [params["min_score"].get(c, 0.0) for c in subset]
        for i, vv in enumerate(views):
            for v in vv:
                v.cam = i
        res = adaptive_fuse([[copy.copy(v) for v in vv] for vv in views], w, ms, params["min_support"])
    else:
        for i, vv in enumerate(views):
            for v in vv:
                v.cam = i
        res = fuse([[copy.copy(v) for v in vv] for vv in views], 0.5) if len(subset) > 1 else views[0]
    return [v.room for v in res]


def evaluate(D, variant, subset, params, split):
    frames = [f for f in D["variants"][variant]["frames"] if f["split"] == split]
    cams = D["cams"]
    r = D["radius"]
    tp = fp = fn = dup = 0
    cerr = []
    far = [0, 0]; occ = [0, 0]; cov = [0, 0]
    rec_missed = rec_found = 0
    fuse_ms = []
    singles = {}
    for f in frames:
        gt = [p for p in f["gt"] if D["region"](p["xy"])]
        G = np.asarray([p["xy"] for p in gt]).reshape(-1, 2)
        t0 = time.perf_counter()
        pred = [p for p in fused_positions(f, D, subset, params) if D["region"](p)]
        fuse_ms.append((time.perf_counter() - t0) * 1000)
        P = np.asarray(pred).reshape(-1, 2)
        Dm = np.linalg.norm(P[:, None] - G[None], axis=2) if len(P) and len(G) else np.zeros((len(P), len(G)))
        m = greedy_match(Dm, r, larger_is_better=False)
        mg = {j for _, j in m}
        mp = {i for i, _ in m}
        tp += len(m); fp += len(P) - len(m); fn += len(G) - len(m)
        dup += sum(1 for i in range(len(P)) if i not in mp and len(G) and (Dm[i] <= r).any())
        cerr.append(len(P) - len(G))
        for j, p in enumerate(gt):
            seen = [c for c in subset if D["in_view"](p, c)]
            cov[1] += 1; cov[0] += int(bool(seen))
            if cams[subset[0]]["centre"] is not None:
                dmin = min(np.linalg.norm(p["xy"] - cams[c]["centre"]) for c in subset)
                if dmin > FAR_M:
                    far[1] += 1; far[0] += int(j in mg)
            oc = [p["occl"].get(c) for c in seen if p["occl"].get(c) is not None]
            if oc and min(oc) >= 0.5:                      # heavily hidden in every camera that sees them
                occ[1] += 1; occ[0] += int(j in mg)
        if len(subset) > 1:                                 # occlusion recovery vs each member alone
            for c in subset:
                key = (id(f), c)
                if key not in singles:
                    sp = [p for p in fused_positions(f, D, [c], params) if D["region"](p)]
                    singles[key] = sp
                sp = np.asarray(singles[key]).reshape(-1, 2)
                for j, p in enumerate(gt):
                    if not D["in_view"](p, c):
                        continue
                    hit = len(sp) and np.min(np.linalg.norm(sp - p["xy"], axis=1)) <= r
                    if not hit:
                        rec_missed += 1; rec_found += int(j in mg)
    out = prf(tp, fp, fn)
    ce = np.asarray(cerr, float) if cerr else np.zeros(1)
    lat = D["variants"][variant]["latency_ms"]
    out.update({
        "frames": len(frames), "count_mae": round(float(np.abs(ce).mean()), 3), "count_rmse": round(float(np.sqrt((ce ** 2).mean())), 3),
        "count_bias": round(float(ce.mean()), 3), "duplicates_per_100": round(100 * dup / max(tp + fn, 1), 2),
        "coverage": round(cov[0] / cov[1], 4) if cov[1] else None,
        "recall_far": round(far[0] / far[1], 4) if far[1] else None, "n_far": far[1],
        "recall_occluded": round(occ[0] / occ[1], 4) if occ[1] else None, "n_occluded": occ[1],
        "occlusion_recovery": round(rec_found / rec_missed, 4) if rec_missed else None, "n_missed_by_a_member": rec_missed,
        "latency_ms_inference_sequential": round(sum(lat[c] for c in subset), 1),
        "latency_ms_fusion": round(float(np.mean(fuse_ms)), 2),
    })
    return out


# ---------------------------------------------------------------- tuning on the dev split only

def tune(D, variant):
    ncam = len(D["cams"])
    base = {"pixel_sigma": 5.0, "seat_sigma": 0.15, "adaptive": False}
    min_score, weight, seat = {}, {}, {}
    for c in range(ncam):
        best = None
        for th in (0.0, 0.35, 0.45, 0.55, 0.65):
            p = dict(base, adaptive=True, min_score={c: th}, weight={c: 1.0}, min_support=0.0)
            r = evaluate_single_view(D, variant, c, p)
            if best is None or r["f1"] > best[0]:
                best = (r["f1"], th, r)
        min_score[c] = best[1]
        weight[c] = max(best[2]["precision"], 0.05)
        seat[c] = localisation_rms(D, variant, c, min_score[c])
    grid = []
    combos = [s for k in (2, 3) for s in itertools.combinations(range(ncam), k)]
    rng = np.random.default_rng(0)
    if len(combos) > 12:                      # tuning sample (dev only); all combos are still reported
        combos = [combos[i] for i in sorted(rng.choice(len(combos), 12, replace=False))]
    for pix in (2.0, 5.0, 10.0):
        for ms in (0.0, 0.3, 0.5):
            p = {"pixel_sigma": pix, "seat_sigma": seat, "adaptive": True, "min_score": min_score, "weight": weight,
                 "min_support": ms}
            f1s = [evaluate(D, variant, list(s), p, "dev")["f1"] for s in combos]
            grid.append((float(np.mean(f1s)), pix, ms))
    _, pix, ms = max(grid)
    return {"pixel_sigma": pix, "seat_sigma": seat, "adaptive": True, "min_score": min_score, "weight": weight,
            "min_support": ms, "dev_grid": grid}


def evaluate_single_view(D, variant, c, params):
    """Dev F1 of camera c on its own, restricted to the people it can see."""
    frames = [f for f in D["variants"][variant]["frames"] if f["split"] == "dev"]
    tp = fp = fn = 0
    for f in frames:
        gt = [p for p in f["gt"] if D["region"](p["xy"]) and D["in_view"](p, c)]
        pred = [v.room for v in views_for(f, D["cams"], [c], params)[0] if v.quality >= params["min_score"].get(c, 0)]
        pred = [p for p in pred if D["region"](p)]
        P, G = np.asarray(pred).reshape(-1, 2), np.asarray([p["xy"] for p in gt]).reshape(-1, 2)
        Dm = np.linalg.norm(P[:, None] - G[None], axis=2) if len(P) and len(G) else np.zeros((len(P), len(G)))
        m = greedy_match(Dm, D["radius"] * 2, larger_is_better=False)   # generous radius: judge detection, not position
        tp += len(m); fp += len(P) - len(m); fn += len(G) - len(m)
    return prf(tp, fp, fn)


def localisation_rms(D, variant, c, th):
    frames = [f for f in D["variants"][variant]["frames"] if f["split"] == "dev"]
    res = []
    p = {"pixel_sigma": 0.0, "seat_sigma": 0.0}
    for f in frames:
        G = np.asarray([q["xy"] for q in f["gt"] if D["in_view"](q, c)]).reshape(-1, 2)
        for v in views_for(f, D["cams"], [c], p)[0]:
            if v.quality >= th and len(G):
                d = float(np.min(np.linalg.norm(G - v.room, axis=1)))
                if d < 2 * D["radius"] * 2:
                    res.append(d)
    return float(np.clip(np.sqrt(np.mean(np.square(res))) if res else 0.3, 0.1, 1.5))


# ---------------------------------------------------------------- geometry of a camera set

def geometry(D, subset):
    cams = [D["cams"][c] for c in subset]
    g = {"cameras": [c["name"] for c in cams], "heights_m": [round(c["height"], 2) for c in cams]}
    if len(cams) >= 2 and all(c["axis"] is not None for c in cams):
        angs = []
        for a, b in itertools.combinations(cams, 2):
            ua, ub = a["axis"][:2] / np.linalg.norm(a["axis"][:2]), b["axis"][:2] / np.linalg.norm(b["axis"][:2])
            angs.append(float(np.degrees(np.arccos(np.clip(ua @ ub, -1, 1)))))
        g["view_direction_difference_deg"] = [round(x) for x in angs]
    if len(cams) >= 2:
        g["camera_separation_m"] = [round(float(np.linalg.norm(a["centre"] - b["centre"])), 1)
                                    for a, b in itertools.combinations(cams, 2)]
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["wildtrack", "citic"], required=True)
    ap.add_argument("--root"); ap.add_argument("--meta"); ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = load_wildtrack(a.root, a.cache) if a.dataset == "wildtrack" else load_citic(a.meta, a.cache)
    ncam = len(D["cams"])
    out = {"dataset": D["name"], "split": "WILDTRACK: first half of time = dev, second half = test" if a.dataset == "wildtrack"
           else "capture 1 = dev, captures 2-3 = test", "radius_m": D["radius"], "variants": {}}
    for variant in D["variants"]:
        t0 = time.time()
        tuned = tune(D, variant)
        base = {"pixel_sigma": 5.0, "seat_sigma": 0.15, "adaptive": False}
        V = {"tuned_params": {k: (v if k != "dev_grid" else None) for k, v in tuned.items()},
             "latency_ms_per_camera": D["variants"][variant]["latency_ms"], "resources": D["variants"][variant]["resources"],
             "combos": []}
        for k in range(1, min(3, ncam) + 1):
            for s in itertools.combinations(range(ncam), k):
                s = list(s)
                row = {"k": k, "cameras": [D["cams"][c]["name"] for c in s], "geometry": geometry(D, s),
                       "default_test": evaluate(D, variant, s, base, "test"),
                       "adaptive_dev": evaluate(D, variant, s, tuned, "dev"),
                       "adaptive_test": evaluate(D, variant, s, tuned, "test")}
                V["combos"].append(row)
        # placement ranking chosen on DEV, reported on TEST
        V["best_by_k"] = {}
        for k in range(1, min(3, ncam) + 1):
            rows = [r for r in V["combos"] if r["k"] == k]
            best = max(rows, key=lambda r: r["adaptive_dev"]["f1"])
            V["best_by_k"][k] = {"cameras": best["cameras"], "geometry": best["geometry"], "chosen_on": "dev F1",
                                 "test": best["adaptive_test"], "test_default_fusion": best["default_test"]}
            for mode in ("default_test", "adaptive_test"):
                vals = {m: [r[mode][m] for r in rows if r[mode][m] is not None] for m in
                        ("precision", "recall", "f1", "count_mae", "coverage", "occlusion_recovery", "recall_far",
                         "recall_occluded", "duplicates_per_100", "latency_ms_inference_sequential", "latency_ms_fusion")}
                V.setdefault("mean_by_k", {}).setdefault(k, {})[mode] = {m: round(float(np.mean(v)), 4) if v else None
                                                                         for m, v in vals.items()}
        out["variants"][variant] = V
        print(variant, f"{time.time() - t0:.0f}s", json.dumps({k: {"cams": v["cameras"], "f1": v["test"]["f1"],
                                                                     "recall": v["test"]["recall"]} for k, v in V["best_by_k"].items()}))
    Path(a.out).mkdir(parents=True, exist_ok=True)
    dump(out, Path(a.out) / f"deploy_{a.dataset}.json")


if __name__ == "__main__":
    main()
