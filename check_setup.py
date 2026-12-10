"""Stage 1 check: run the pose model on ONE image and print what it found.

    python check_setup.py path/to/photo.jpg          # print results
    python check_setup.py path/to/photo.jpg --show   # also show a window (not saved)

Use a photo of consenting team members or a public sample image.
"""

import argparse
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp import privacy  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.features import person_features  # noqa: E402
from ceapp.pose import RTMLibPose  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image")
    ap.add_argument("--show", action="store_true")
    args = ap.parse_args()

    import cv2
    import onnxruntime as ort

    print(f"Python {platform.python_version()} on {platform.machine()} ({platform.system()})")
    print(f"ONNX Runtime {ort.__version__}, providers: {ort.get_available_providers()}")

    cfg = load_config()
    privacy.enable()  # prove the model runs with the network blocked
    pose = RTMLibPose(project_path(cfg["model"]["models_dir"]), cfg["model"]["preset"], cfg["model"]["device"])

    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"Could not read image: {args.image}")
    t0 = time.perf_counter()
    kps, scores = pose(img)
    ms = (time.perf_counter() - t0) * 1000
    usable = [p for p in (person_features(k, s, cfg) for k, s in zip(kps, scores)) if p]

    print(f"\nPeople detected: {len(kps)}  (usable upper body: {len(usable)})")
    print(f"Time for this image: {ms:.0f} ms on {cfg['model']['device']}")
    for i, p in enumerate(usable):
        print(f"  person {i}: facing_front={p.facing_front} head_up={p.head_up} "
              f"hand_raised={p.hand_raised} confidence={p.conf_mean:.2f}")
    print("\nNetwork was blocked during this test, so the model runs fully offline.")

    if args.show:
        thr = cfg["features"]["keypoint_conf"]
        for k, s in zip(kps, scores):
            for (x, y), c in zip(k[:11], s[:11]):
                if c >= thr:
                    cv2.circle(img, (int(x), int(y)), 4, (0, 200, 255), -1)
        cv2.imshow("Keypoints (not saved) - press any key", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
