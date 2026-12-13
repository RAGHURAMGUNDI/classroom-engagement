"""Plumbing test of the WILDTRACK evaluation on a tiny made-up dataset in WILDTRACK's format.
Checks the maths (calibration, ground projection, matching, fusion), not model accuracy."""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import wildtrack as wt  # noqa: E402


def _make(tmp, drop_cam0=False):
    import cv2
    root = tmp / "wt"
    (root / "calibrations" / "intrinsic_zero").mkdir(parents=True)
    (root / "calibrations" / "extrinsic").mkdir(parents=True)
    (root / "annotations_positions").mkdir(parents=True)
    K = np.array([[1100.0, 0, 960], [0, 1100.0, 540], [0, 0, 1]])
    cams = []
    rng = np.random.default_rng(0)
    for i, name in enumerate(wt.CAM_NAMES):
        ang = 2 * np.pi * i / 7
        pos = np.array([3 + 14 * np.cos(ang), 9 + 20 * np.sin(ang), 4.0])
        target = np.array([3.0, 9.0, 0.0])
        z = target - pos; z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1.0]); x /= np.linalg.norm(x)
        y = np.cross(z, x)
        R = np.vstack([x, y, z]); t = -R @ pos
        rvec, _ = cv2.Rodrigues(R)
        (root / "calibrations" / "intrinsic_zero" / f"intr_{name}.xml").write_text(
            "<opencv_storage><camera_matrix type_id='opencv-matrix'><rows>3</rows><cols>3</cols><dt>d</dt><data>"
            + " ".join(map(str, K.ravel())) + "</data></camera_matrix></opencv_storage>")
        (root / "calibrations" / "extrinsic" / f"extr_{name}.xml").write_text(
            f"<opencv_storage><rvec>{' '.join(map(str, rvec.ravel()))}</rvec><tvec>{' '.join(map(str, t * 100))}</tvec></opencv_storage>")
        cams.append((R, t))
    frames, recs = [], []
    for f in range(4):
        fr = f"{f * 5:08d}"
        frames.append(fr)
        people = []
        for pid in range(12):
            x, y = rng.uniform(-2, 8), rng.uniform(-8, 26)
            ix, iy = int(round((x * 100 + 300) / 2.5)), int(round((y * 100 + 900) / 2.5))
            views = []
            for c, (R, t) in enumerate(cams):
                feet = K @ (R @ np.array([ix * 2.5 / 100 - 3, iy * 2.5 / 100 - 9, 0]) + t)
                head = K @ (R @ np.array([ix * 2.5 / 100 - 3, iy * 2.5 / 100 - 9, 1.7]) + t)
                u, v = feet[:2] / feet[2]; uh, vh = head[:2] / head[2]
                h = abs(v - vh); w = 0.4 * h
                if feet[2] > 0 and 0 < u < 1920 and 0 < vh and v < 1080:
                    views.append({"viewNum": c, "xmin": u - w / 2, "ymin": min(v, vh), "xmax": u + w / 2, "ymax": v})
                else:
                    views.append({"viewNum": c, "xmin": -1, "ymin": -1, "xmax": -1, "ymax": -1})
            people.append({"personID": pid, "positionID": iy * 480 + ix, "views": views})
        (root / "annotations_positions" / f"{fr}.json").write_text(json.dumps(people))
        for c in range(7):
            ps = []
            for p in people:
                v = p["views"][c]
                if v["xmin"] == -1 or (drop_cam0 and c == 0):
                    continue
                ps.append({"box": [v["xmin"], v["ymin"], v["xmax"], v["ymax"]],
                           "foot": [(v["xmin"] + v["xmax"]) / 2, v["ymax"]], "score": 0.9})
            recs.append({"frame": fr, "cam": c, "latency_ms": 100.0, "people": ps})
    cache = tmp / "cache"; cache.mkdir()
    (cache / "hardware.json").write_text("{}")
    (cache / "detections_test.json").write_text(json.dumps(
        {"preset": "test", "frames": frames, "wall_s": 1.0, "resources": {}, "records": recs}))
    return root, cache


def test_perfect_detections_score_perfectly(tmp_path):
    root, cache = _make(tmp_path)
    wt.cmd_evaluate(types.SimpleNamespace(root=str(root), cache=str(cache), out=str(tmp_path / "out")))
    R = json.loads((tmp_path / "out" / "wildtrack_results.json").read_text())
    assert R["calibration_check_px"]["median"] < 1.0
    P = R["presets"]["test"]
    assert P["single_view"]["iou_0.5"]["recall"] == 1.0 and P["single_view"]["iou_0.5"]["precision"] == 1.0
    assert P["fused_all_r0.5"]["recall"] == 1.0 and P["fused_all_r0.5"]["duplicates"] == 0
    assert P["gt_coverage_by_cameras"]["7"]["mean"] >= P["gt_coverage_by_cameras"]["1"]["mean"]


def test_fusion_recovers_people_a_blind_camera_misses(tmp_path):
    root, cache = _make(tmp_path, drop_cam0=True)
    wt.cmd_evaluate(types.SimpleNamespace(root=str(root), cache=str(cache), out=str(tmp_path / "out")))
    P = json.loads((tmp_path / "out" / "wildtrack_results.json").read_text())["presets"]["test"]
    rec = P["occlusion_recovery"]["CVLab1"]
    assert rec["missed_by_camera"] > 0 and rec["recovery_rate"] > 0.9
