"""Check that REAL pose inference works on this computer (made for Apple Silicon Macs).

    python verify_pose_backend.py                    # preset from config.yaml
    python verify_pose_backend.py --all              # lightweight, balanced, crowded
    python verify_pose_backend.py --image some.jpg   # also time it on a real photo (not saved anywhere)
    python verify_pose_backend.py --contract-only    # stand-in models only (no downloads needed)

What it checks and writes to outputs/pose_check.json:
 1. platform: macOS version, arm64 vs x86_64 (Rosetta), Python version
 2. package versions and whether they match requirements.txt
 3. ONNX Runtime providers (CPU, CoreML)
 4. model files: present, SHA-256 recorded in models/CHECKSUMS.json on first run and
    compared on every later run (detects a corrupted or swapped file)
 5. model input/output names and shapes, compared with what rtmlib expects
 6. inference on a blank frame and on synthetic frames with 1, 10 and 30 person boxes:
    output shapes, finite values, time per frame for CPU and (if available) CoreML
 7. optionally a real photo you give with --image: number of people found, time

It never sends anything anywhere. Model download is a separate step
(download_models.py) and is the only step that needs the internet.
A PASS here means "the real models load and run with the right shapes at this
speed". It does NOT mean the indicators are accurate: that needs the real-video
validation protocol (docs/validation_protocol.md).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402

from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.pose import PRESETS, RTMLibPose, model_files  # noqa: E402

EXPECTED_IO = {  # from the released ONNX SDK files
    "det": {"inputs": 1, "out_last_dim": 5},
    "rtmpose": {"inputs": 1, "outputs": 2},
    "rtmo": {"inputs": 1, "outputs": 2},
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pinned_versions() -> dict:
    out = {}
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if "==" in line:
            name, rest = line.split("==", 1)
            ver, _, marker = rest.partition(";")
            out.setdefault(name.strip().lower(), []).append((ver.strip(), marker.strip()))
    return out


def installed(name: str):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def io_summary(path: Path) -> dict:
    import onnxruntime as ort
    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {"inputs": [(i.name, i.shape) for i in s.get_inputs()],
            "outputs": [(o.name, o.shape) for o in s.get_outputs()]}


def people_frame(n: int, hw=(720, 1280), seed=0) -> np.ndarray:
    """A synthetic frame with n stick-figure people (for timing only, not accuracy)."""
    import cv2
    rng = np.random.default_rng(seed)
    img = np.full((*hw, 3), 200, np.uint8)
    for _ in range(n):
        x, y, s = rng.uniform(60, hw[1] - 60), rng.uniform(80, hw[0] - 120), rng.uniform(25, 45)
        cv2.circle(img, (int(x), int(y)), int(s * 0.5), (60, 60, 60), -1)
        cv2.rectangle(img, (int(x - s * 0.6), int(y + s * 0.5)), (int(x + s * 0.6), int(y + s * 2)), (40, 40, 90), -1)
    return img


def time_it(pose, img, repeats=10, **kw):
    pose(img, **kw)  # warm-up (CoreML compiles on first call)
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        k, s = pose(img, **kw)
        ts.append(time.perf_counter() - t0)
    return k, s, float(np.median(ts)), float(np.percentile(ts, 90))


def run_device(pose, preset, dev, args, check):
    """Timing and shape checks for one loaded model on one device. Returns (rows, reference output)."""
    rows = {}
    blank = np.zeros((720, 1280, 3), np.uint8)
    k, s, med, p90 = time_it(pose, blank, args.repeats)
    check(f"{preset}/{dev}: blank 1280x720 frame runs", k.ndim == 3 and k.shape[1:] == (17, 2),
          f"{len(k)} people, {1000 * med:.1f} ms")
    rows["blank_frame_ms"] = round(1000 * med, 1)
    for n in (1, 10, 30):
        k, s, med, p90 = time_it(pose, people_frame(n), args.repeats)
        rows[f"drawn_{n}"] = {"people_found": int(len(k)), "median_ms": round(1000 * med, 1),
                              "p90_ms": round(1000 * p90, 1)}
        print(f"info  {preset}/{dev}: frame with {n} drawn figures: found {len(k)}, {1000 * med:.1f} ms "
              "(timing only; drawings are not people)")
    img = people_frame(0)
    boxes = [[40 + 40 * (i % 30), 100 + 5 * (i // 30), 80 + 40 * (i % 30), 220] for i in range(60)]
    if PRESETS[preset]["kind"] == "two_stage":
        # keypoint-model cost with N people: rtmlib's per-box loop vs our batched call
        for n in (1, 10, 30, 60):
            b = boxes[:n]
            t_loop, t_batch = [], []
            pose._pose(img, bboxes=b)
            pose._keypoints(img, b)
            for _ in range(args.repeats):
                t0 = time.perf_counter(); kl, _ = pose._pose(img, bboxes=b); t_loop.append(time.perf_counter() - t0)
                t0 = time.perf_counter(); kb, _ = pose._keypoints(img, b); t_batch.append(time.perf_counter() - t0)
            kl = np.asarray(kl).reshape(-1, 17, 2)
            diff = float(np.max(np.abs(kl - kb))) if len(kb) else 0.0
            rows[f"keypoints_{n}_people"] = {"per_box_loop_ms": round(1000 * float(np.median(t_loop)), 1),
                                             "batched_ms": round(1000 * float(np.median(t_batch)), 1),
                                             "batched_vs_loop_max_px": round(diff, 4),
                                             "batched_used": bool(pose._batch_ok)}
            check(f"{preset}/{dev}: keypoints for {n} people (batched = per-box within 0.5 px)",
                  kb.shape == (n, 17, 2) and diff < 0.5,
                  f"loop {rows[f'keypoints_{n}_people']['per_box_loop_ms']} ms, "
                  f"batched {rows[f'keypoints_{n}_people']['batched_ms']} ms, diff {diff:.3f} px")
        ref = pose._keypoints(img, boxes[:10])
    else:
        ref = pose(people_frame(10, seed=3))
    if args.image:
        import cv2
        im = cv2.imread(args.image)
        if im is not None:
            k, s, med, p90 = time_it(pose, im, args.repeats)
            rows["image"] = {"people_found": int(len(k)), "median_ms": round(1000 * med, 1), "fps": round(1 / med, 2)}
            print(f"      real photo: {len(k)} people, {rows['image']['median_ms']} ms/frame")
            del im
    return rows, ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--image", help="a real photo to time on (read only, never saved)")
    ap.add_argument("--contract-only", action="store_true", help="use stand-in models (no real files)")
    ap.add_argument("--repeats", type=int, default=10)
    args = ap.parse_args()

    cfg = load_config()
    report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": [], "verdict": None}

    def check(name, ok, detail=""):
        report["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")

    # 1. platform
    mach = platform.machine()
    report["platform"] = {"system": platform.system(), "mac_ver": platform.mac_ver()[0], "machine": mach,
                          "python": platform.python_version()}
    check("python 3.12 or newer", sys.version_info >= (3, 12), platform.python_version())
    if platform.system() == "Darwin":
        check("native arm64 Python (not Rosetta)", mach == "arm64", mach)

    # 2. packages
    pins, bad = pinned_versions(), []
    for name, opts in pins.items():
        have = installed(name)
        if have and not any(have == v for v, _ in opts):
            bad.append(f"{name} {have} (pinned {'/'.join(v for v, _ in opts)})")
        if have is None and name not in {"pytest"}:
            bad.append(f"{name} missing")
    check("installed packages match requirements.txt", not bad, "; ".join(bad))
    try:
        import cv2
        check("OpenCV imports (opencv-python and opencv-contrib-python share cv2)", True, cv2.__version__)
    except Exception as e:
        check("OpenCV imports", False, repr(e))

    # 3. providers
    import onnxruntime as ort
    prov = ort.get_available_providers()
    report["providers"] = prov
    check("ONNX Runtime CPU provider", "CPUExecutionProvider" in prov, ", ".join(prov))
    devices = ["cpu"] + (["mps"] if "CoreMLExecutionProvider" in prov else [])

    # 4-6. models
    if args.contract_only:
        import tempfile
        from ceapp.stub_onnx import write_preset
        models_dir = Path(tempfile.mkdtemp())
        report["models"] = "STAND-IN models (contract test only, not real inference)"
    else:
        models_dir = project_path(cfg["model"]["models_dir"])
    presets = list(PRESETS) if args.all else [args.preset or cfg["model"]["preset"]]
    sums_path = models_dir / "CHECKSUMS.json"
    sums = json.loads(sums_path.read_text()) if sums_path.exists() and not args.contract_only else {}
    report["presets"] = {}
    for preset in presets:
        if args.contract_only:
            write_preset(models_dir, preset)
        files = model_files(models_dir, preset)
        r = report["presets"][preset] = {}
        missing = [str(p) for p in files.values() if not p.exists()]
        if missing:
            check(f"{preset}: model files present", False, f"run: python download_models.py --preset {preset}")
            continue
        for role, p in files.items():
            digest = sha256(p)
            key = f"{preset}/{p.name}"
            if not args.contract_only:
                if key in sums:
                    check(f"{key}: checksum unchanged", sums[key] == digest, digest[:16])
                else:
                    sums[key] = digest
                    print(f"note  {key}: checksum recorded {digest[:16]}... (compare with a teammate's copy)")
            io = io_summary(p)
            r[f"{role}_io"] = io
            if role == "det":
                ok = len(io["inputs"]) == 1 and io["outputs"][0][1][-1] == 5
                check(f"{preset}: detector I/O (1 input, (1,N,5) boxes with NMS)", ok, str(io["outputs"]))
            elif PRESETS[preset]["kind"] == "two_stage":
                # released files: [batch, K, 384] and [batch, K, 512]; K may be a symbolic name
                shp = [o[1] for o in io["outputs"]]
                ok = len(shp) == 2 and shp[0][-1] == 2 * PRESETS[preset]["pose_input"][0] \
                    and shp[1][-1] == 2 * PRESETS[preset]["pose_input"][1]
                check(f"{preset}: RTMPose I/O (simcc_x, simcc_y; SimCC split 2.0)", ok, str(shp))
                r["pose_batch_dim"] = str(io["inputs"][0][1][0])
            else:
                # released file: all dims symbolic ([batch, N, 5] and [batch, N, 17, 3] at run time);
                # check ranks here and concrete shapes on a real run below
                shp = [o[1] for o in io["outputs"]]
                ok = len(shp) == 2 and len(shp[0]) == 3 and len(shp[1]) == 4
                if ok and isinstance(shp[0][-1], int):
                    ok = shp[0][-1] == 5 and shp[1][-2:] == [17, 3]
                check(f"{preset}: RTMO I/O (dets rank 3, keypoints rank 4)", ok, str(shp))
                try:
                    import onnxruntime as ort
                    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
                    h, w = PRESETS[preset]["pose_input"][1], PRESETS[preset]["pose_input"][0]
                    outs = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, h, w), np.float32)})
                    real = [list(o.shape) for o in outs]
                    ok2 = real[0][-1] == 5 and real[1][-2:] == [17, 3]
                    check(f"{preset}: RTMO run-time shapes", ok2, str(real))
                except Exception as e:
                    check(f"{preset}: RTMO run-time shapes", False, repr(e)[:200])

        ref_out = {}
        for dev in devices:
            try:
                pose = RTMLibPose(models_dir, preset, dev)
            except Exception as e:
                check(f"{preset}/{dev}: load", False, repr(e)[:300])
                continue
            if pose.device_notes:
                r[f"{dev}_fallback"] = pose.device_notes
                print("note  " + "; ".join(pose.device_notes))
            try:
                self_check = run_device(pose, preset, dev, args, check)
            except Exception as e:
                check(f"{preset}/{dev}: inference", False, repr(e)[:300])
                continue
            rows, ref_out[dev] = self_check
            r[dev] = rows
        if "cpu" in ref_out and "mps" in ref_out:
            (k1, _), (k2, _) = ref_out["cpu"], ref_out["mps"]
            same_n = len(k1) == len(k2)
            diff = float(np.max(np.abs(np.sort(k1.reshape(len(k1), -1), 0) - np.sort(k2.reshape(len(k2), -1), 0)))) \
                if same_n and len(k1) else 0.0
            r["cpu_vs_coreml_max_px"] = diff
            check(f"{preset}: CoreML/fallback device gives the same keypoints as CPU (< 2 px)", same_n and diff < 2.0,
                  f"people {len(k1)} vs {len(k2)}, max difference {diff:.2f} px")

    if sums and not args.contract_only:
        sums_path.write_text(json.dumps(sums, indent=2))
    fails = [c for c in report["checks"] if not c["ok"]]
    report["verdict"] = "PASS" if not fails else f"FAIL ({len(fails)} checks)"
    if args.contract_only:
        report["verdict"] += " - stand-in models only; real inference NOT verified"
    out = ROOT / "outputs" / "pose_check.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    print(f"\n{report['verdict']}. Report: {out}")
    print("Drawn figures are only for timing; people_found on them is not an accuracy measure.")
    sys.exit(0 if not fails else 1)


if __name__ == "__main__":
    main()
