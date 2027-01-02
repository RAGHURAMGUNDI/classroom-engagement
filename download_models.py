"""One-time download of the pose model files into the local models/ folder.

This is the ONLY step that needs the internet. After it, the app runs offline.

    python download_models.py                  # lightweight (default, for laptops)
    python download_models.py --preset balanced
    python download_models.py --all
    python download_models.py --from-release   # copy from this repo's private release "models-v1"
                                                 # (needs the GitHub CLI, logged in: gh auth login)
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


def fetch_silero(models_dir: Path) -> None:
    """Silero VAD (MIT): extract the ONNX file and its licence from the official `silero-vad`
    wheel on PyPI. The wheel's PyTorch dependency is NOT installed; ONNX Runtime runs it."""
    import hashlib
    import subprocess
    import tempfile
    import zipfile
    dest = models_dir / "vad" / "silero_vad.onnx"
    if dest.exists():
        print(f"  already have {dest}")
        return
    tmp = Path(tempfile.mkdtemp())
    subprocess.run([sys.executable, "-m", "pip", "download", "--no-deps", "--quiet", "-d", str(tmp),
                    "silero-vad==6.3"], check=True)
    whl = next(tmp.glob("silero_vad-*.whl"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(whl) as z:
        dest.write_bytes(z.read("silero_vad/data/silero_vad.onnx"))
        lic = [n for n in z.namelist() if n.endswith("LICENSE")][0]
        (dest.parent / "LICENSE.silero-vad").write_bytes(z.read(lic))
    print(f"  saved {dest} (sha256 {hashlib.sha256(dest.read_bytes()).hexdigest()[:16]}..., MIT licence copied)")


DEFAULT_REPO = "RAGHURAMGUNDI/classroom-engagement"


def _repo_from_git(run) -> str:
    """owner/name from this clone's 'origin' remote (https or ssh form); the project repo otherwise."""
    import re
    try:
        url = run(["git", "remote", "get-url", "origin"], check=True, capture_output=True, text=True).stdout
    except Exception:
        return DEFAULT_REPO
    m = re.search(r"github\.com[:/]([^/\s]+/[^/\s]+?)(?:\.git)?\s*$", url or "")
    return m.group(1) if m else DEFAULT_REPO


def download_release(tag: str, dest: Path, run=None) -> None:
    """Download every asset of the private release into dest with the GitHub CLI.

    Tries `gh release download` first; if that fails (some networks and CI runners allow only
    GitHub's REST API), downloads each asset with `gh api`. Problems end in a plain message
    with what to do, never a Python traceback."""
    import json
    import subprocess
    run = run or subprocess.run
    try:
        run(["gh", "release", "download", tag, "-D", str(dest), "--clobber"], check=True, capture_output=True)
        return
    except FileNotFoundError:
        raise SystemExit("The GitHub CLI (gh) is not installed. Install it (Mac: brew install gh), run "
                         "'gh auth login', then run this again. Or use: python download_models.py --all")
    except subprocess.CalledProcessError:
        pass                                           # try the REST API below
    repo = _repo_from_git(run)
    try:
        out = run(["gh", "api", f"repos/{repo}/releases/tags/{tag}"], check=True, capture_output=True, text=True).stdout
        assets = json.loads(out).get("assets") or []
        if not assets:
            raise SystemExit(f"Release '{tag}' of {repo} has no files.")
        for a in assets:
            with open(dest / a["name"], "wb") as fh:
                run(["gh", "api", "-H", "Accept: application/octet-stream",
                     f"repos/{repo}/releases/assets/{a['id']}"], check=True, stdout=fh)
    except subprocess.CalledProcessError:
        raise SystemExit(f"Could not download release '{tag}' of {repo}. Check 'gh auth status' (log in with "
                         "'gh auth login' using an account that can see the private repository) and the "
                         "internet connection, then run this again. Or use: python download_models.py --all")


def from_release(models_dir: Path, tag: str = "models-v1", run=None) -> None:
    """Fetch the files CI published to the private release and put them where the app expects
    them (asset names use '__' for folders). Checks every file against SHA256SUMS.txt."""
    import hashlib
    import tempfile
    tmp = Path(tempfile.mkdtemp())
    download_release(tag, tmp, run=run)
    if not (tmp / "SHA256SUMS.txt").exists():
        raise SystemExit(f"Release '{tag}' has no SHA256SUMS.txt, so the files cannot be checked: nothing installed.")
    sums = {}
    for line in (tmp / "SHA256SUMS.txt").read_text().splitlines():
        h, name = line.split(maxsplit=1)
        sums[name.strip().lstrip("./")] = h
    for f in sorted(tmp.glob("*.onnx")):
        rel = f.name.replace("__", "/")
        digest = hashlib.sha256(f.read_bytes()).hexdigest()
        if sums.get(rel) != digest:
            raise SystemExit(f"Checksum mismatch for {rel}: not installed.")
        dest = models_dir / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dest)
        print(f"  installed {rel} (sha256 ok)")
    for extra in ("SHA256SUMS.txt", "LICENCES.md"):
        if (tmp / extra).exists():
            shutil.copy(tmp / extra, models_dir / extra)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=list(PRESETS), default=None)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--vad", action="store_true", help="also fetch the Silero VAD model (optional audio)")
    ap.add_argument("--from-release", action="store_true",
                    help="copy every model from this repo's private GitHub release 'models-v1'")
    args = ap.parse_args()
    cfg = load_config()
    models_dir = project_path(cfg["model"]["models_dir"])
    if args.from_release:
        from_release(models_dir)
        print("\nDone. Next: python verify_pose_backend.py")
        return
    presets = list(PRESETS) if args.all else [args.preset or cfg["model"]["preset"]]
    if args.vad:
        print("Silero VAD:")
        fetch_silero(models_dir)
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
    print("non-commercial academic research only and see docs/licences.md. Share them only inside the project")
    print("(the private release 'models-v1'); never make them public.")


if __name__ == "__main__":
    main()
