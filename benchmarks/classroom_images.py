"""Student detection on real classroom IMAGES with per-student boxes (YOLO-format datasets).

Works with any dataset laid out as   <root>/images/*.jpg   and   <root>/labels/*.txt
(YOLO lines: "class cx cy w h", normalised), e.g. SCB-Dataset, STBD-08, Roboflow exports.

Classroom labels usually box only the VISIBLE part of a seated student (head and upper body,
desk in front), so a full-body IoU test would be unfair. A detected person counts as a match
for a labelled student when the person's upper-body anchor (shoulder midpoint, else nose) lies
inside that student's box; matching is one-to-one, closest to the box centre first.

What is reported (aggregates only, nothing per image is written unless --per-image):
  * recall overall and by labelled box height (small < 40 px, medium 40-100, large > 100)
  * precision and F1 ONLY if --exhaustive is given, i.e. the dataset labels EVERY student in
    every image. Behaviour datasets that label only some behaviours are not exhaustive, and
    unmatched detections there are not false positives.
  * per-image count error (|detected - labelled|) only with --exhaustive
  * latency per image

This measures whether the app FINDS students. It says nothing about attention or engagement.
Use only data whose terms allow your use; do not commit the images (see docs/DATASETS_USED.md).

    python benchmarks/classroom_images.py --root <dataset dir> --classes 0 1 2 --exhaustive \
        --presets lightweight balanced crowded crowded+tiles --out results/classroom_images
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

from common import dump, prf  # noqa: E402

SIZE_BINS = (("small_lt40px", 0, 40), ("medium_40_100px", 40, 100), ("large_gt100px", 100, 1e9))


def read_yolo_labels(path: Path, w: int, h: int, classes: Optional[Sequence[int]]) -> List[List[float]]:
    boxes = []
    if not path.exists():
        return boxes
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        c = int(float(parts[0]))
        if classes is not None and c not in classes:
            continue
        cx, cy, bw, bh = (float(v) for v in parts[1:5])
        boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return boxes


def merge_duplicates(boxes: List[List[float]], thr: float = 0.85) -> List[List[float]]:
    """Behaviour datasets sometimes give one student two labels (e.g. 'reading' and 'bow head')
    with near-identical boxes; count that student once."""
    from common import iou
    out: List[List[float]] = []
    for b in boxes:
        if all(iou(b, o) < thr for o in out):
            out.append(b)
    return out


def anchor(k: np.ndarray, s: np.ndarray, conf: float = 0.3) -> Optional[List[float]]:
    if s[5] >= conf and s[6] >= conf:
        return [float((k[5, 0] + k[6, 0]) / 2), float((k[5, 1] + k[6, 1]) / 2)]
    if s[0] >= conf:
        return [float(k[0, 0]), float(k[0, 1])]
    m = s >= conf
    if m.sum() >= 3:
        return [float(k[m, 0].mean()), float(k[m, 1].mean())]
    return None


def match_anchors(anchors: List[List[float]], gts: List[List[float]]) -> List[tuple]:
    """One-to-one: anchor i matches box j if it lies inside it; closest to the box centre first."""
    pairs = []
    for i, (x, y) in enumerate(anchors):
        for j, (x0, y0, x1, y1) in enumerate(gts):
            if x0 <= x <= x1 and y0 <= y <= y1:
                d = ((x - (x0 + x1) / 2) / max(x1 - x0, 1)) ** 2 + ((y - (y0 + y1) / 2) / max(y1 - y0, 1)) ** 2
                pairs.append((d, i, j))
    pairs.sort()
    used_i, used_j, out = set(), set(), []
    for _, i, j in pairs:
        if i in used_i or j in used_j:
            continue
        used_i.add(i); used_j.add(j); out.append((i, j))
    return out


def evaluate_image(anchors: List[List[float]], gts: List[List[float]]) -> Dict:
    m = match_anchors(anchors, gts)
    matched = {j for _, j in m}
    by_size = {name: [0, 0] for name, _, _ in SIZE_BINS}      # [found, labelled]
    for j, (x0, y0, x1, y1) in enumerate(gts):
        hgt = y1 - y0
        for name, lo, hi in SIZE_BINS:
            if lo <= hgt < hi:
                by_size[name][1] += 1
                by_size[name][0] += int(j in matched)
    return {"tp": len(m), "fp": len(anchors) - len(m), "fn": len(gts) - len(m),
            "n_det": len(anchors), "n_gt": len(gts), "by_size": by_size}


def summarise(per_image: List[Dict], exhaustive: bool) -> Dict:
    tp = sum(r["tp"] for r in per_image)
    fp = sum(r["fp"] for r in per_image)
    fn = sum(r["fn"] for r in per_image)
    out: Dict = {"images": len(per_image), "labelled_students": tp + fn,
                 "recall": round(tp / (tp + fn), 4) if tp + fn else None}
    sizes = {}
    for name, _, _ in SIZE_BINS:
        f = sum(r["by_size"][name][0] for r in per_image)
        n = sum(r["by_size"][name][1] for r in per_image)
        sizes[name] = {"labelled": n, "recall": round(f / n, 4) if n else None}
    out["recall_by_box_height"] = sizes
    if exhaustive:
        out.update({k: v for k, v in prf(tp, fp, fn).items()})
        err = np.array([abs(r["n_det"] - r["n_gt"]) for r in per_image], float)
        out["count_mae_per_image"] = round(float(err.mean()), 3) if err.size else None
        gt = np.array([r["n_gt"] for r in per_image], float)
        out["mean_students_per_image"] = round(float(gt.mean()), 2) if gt.size else None
    else:
        out["precision"] = "not reported: dataset does not label every student"
    lat = [r["latency_ms"] for r in per_image if "latency_ms" in r]
    if lat:
        out["latency_ms_median"] = round(float(np.median(lat)), 1)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="dataset folder with images/ and labels/")
    ap.add_argument("--classes", type=int, nargs="*", default=None,
                    help="label classes that are a person (default: all)")
    ap.add_argument("--exhaustive", action="store_true", help="dataset labels every student in every image")
    ap.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"])
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--dataset-name", default="classroom_images")
    ap.add_argument("--out", default="results/classroom_images")
    ap.add_argument("--per-image", action="store_true", help="also write per-image counts (no pixels)")
    a = ap.parse_args(argv)

    import cv2
    from ceapp.pose import RTMLibPose
    from common import hardware_report

    root = Path(a.root)
    imgs = sorted(p for ext in ("jpg", "jpeg", "png") for p in map(Path, glob.glob(str(root / "**" / f"*.{ext}"),
                                                                                recursive=True)))
    imgs = [p for p in imgs if "images" in p.parts]
    if a.max_images:
        imgs = imgs[: a.max_images]
    if not imgs:
        raise SystemExit(f"No images under {root}/**/images/")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    result = {"dataset": a.dataset_name, "exhaustive_labels": a.exhaustive, "classes": a.classes,
              "matching": "upper-body anchor inside labelled box, one-to-one",
              "hardware": hardware_report(), "presets": {}}
    for preset in a.presets:
        tiles = preset.endswith("+tiles")
        pose = RTMLibPose(ROOT / "models", preset.replace("+tiles", ""), "cpu", 0.3)
        rows = []
        for p in imgs:
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            parts = list(p.parts)
            parts[len(parts) - 1 - parts[::-1].index("images")] = "labels"
            lab = Path(*parts).with_suffix(".txt")
            gts = merge_duplicates(read_yolo_labels(lab, w, h, a.classes))
            t0 = time.perf_counter()
            k, s = pose(img, tiles=tiles)
            lat = (time.perf_counter() - t0) * 1000
            anchors = [an for an in (anchor(kk, ss) for kk, ss in zip(k, s)) if an is not None]
            r = evaluate_image(anchors, gts)
            r["latency_ms"] = round(lat, 1)
            if a.per_image:
                r["image"] = p.name
            rows.append(r)
        result["presets"][preset] = summarise(rows, a.exhaustive)
        print(preset, json.dumps(result["presets"][preset]), flush=True)
        if a.per_image:
            dump(rows, out / f"per_image_{preset.replace('+', '_')}.json")
    dump(result, out / f"{a.dataset_name}.json")


if __name__ == "__main__":
    main()
