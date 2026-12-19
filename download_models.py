"""One-time download of the pose model files into the local models/ folder.

This is the ONLY step that needs the internet. After it, the app runs offline.

    python download_models.py                  # lightweight (default, for laptops)
    python download_models.py --preset balanced
    python download_models.py --all
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.pose import PRESETS, model_files  # noqa: E402


def fetch(url: str, dest: Path) -> None:
    from rtmlib.tools.file import download_checkpoint  # downloads + unzips to a cache

    if dest.exists():
        print(f"  already have {dest.relative_to(dest.parents[2])}")
        return
    onnx = download_checkpoint(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, dest)
    print(f"  saved {dest.relative_to(dest.parents[2])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    models_dir = project_path(cfg["model"]["models_dir"])
    presets = list(PRESETS) if args.all else [args.preset or cfg["model"]["preset"]]
    for p in presets:
        print(f"Preset '{p}':")
        files = model_files(models_dir, p)
        spec = PRESETS[p]
        if "det" in files:
            fetch(spec["det_url"], files["det"])
        fetch(spec["pose_url"], files["pose"])
    print("\nDone. Next: python verify_pose_backend.py   (records checksums, checks shapes and speed)")
    print("Licence note: the OpenMMLab code is Apache-2.0, but these weights were trained on third-party")
    print("datasets, some with non-commercial terms (e.g. Human-Art for the YOLOX detector). Use for")
    print("non-commercial academic research only and see docs/licences.md. Do not redistribute the files.")


if __name__ == "__main__":
    main()
