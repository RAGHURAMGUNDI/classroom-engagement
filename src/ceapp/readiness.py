"""Checks before a live class: Python, config, model files, storage, cameras.

Each check returns a Check with a plain-language detail and, when it fails, what to do.
Camera probes open the source, read ONE frame into memory to learn its size, and drop it:
nothing is saved. Network cameras are probed only if they pass the same allowlist the
session itself uses (privacy.approved_camera_hosts, private LAN addresses only).
"""

from __future__ import annotations

import shutil
import sys
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

from . import netaudit, privacy
from .config import DEFAULT_CONFIG, ConfigError, load_config, project_path, read_yaml, unknown_settings

MIN_FREE_MB = 200          # the database grows by well under 1 MB per lecture; this is a wide margin


@dataclass
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""
    fatal: bool = True       # a failed non-fatal check is a warning: the session can still start

    @property
    def status(self) -> str:
        return "OK" if self.ok else ("FAIL" if self.fatal else "WARN")


def check_python(version=None) -> Check:
    v = tuple(version or sys.version_info[:2])
    ok = v >= (3, 12)
    return Check("Python", ok, f"Python {v[0]}.{v[1]}",
                 "" if ok else "Use Python 3.12 or 3.13 (see README, 'Setup on a Mac').", fatal=False)


def check_config(path: Optional[str] = None, overrides: Optional[Dict] = None):
    """Returns (Check, cfg or None)."""
    name = str(path or "config.yaml")
    try:
        cfg = load_config(path, overrides)
    except FileNotFoundError:
        return Check("Config", False, f"{name} not found", "Run from the project folder or pass --config."), None
    except ConfigError as e:
        return Check("Config", False, str(e), f"Edit {name} and fix the lines listed above."), None
    except Exception as e:   # YAML syntax errors and the like
        return Check("Config", False, f"{name} could not be read: {e}",
                     "Check indentation and quotes near the line mentioned."), None
    return Check("Config", True, f"{name} is valid"), cfg


def check_unknown_settings(path: Optional[str] = None) -> Optional[Check]:
    """Warn (never block) about names in the config file the program does not know: a typo such as
    'min_group_sise' is otherwise ignored silently and the default value used."""
    from pathlib import Path
    try:
        warnings = unknown_settings(read_yaml(Path(path) if path else DEFAULT_CONFIG))
    except (OSError, ConfigError):
        return None
    if not warnings:
        return None
    return Check("Config names", False, "; ".join(warnings),
                 f"Fix the spelling in {path or 'config.yaml'} (or delete the line).", fatal=False)


def check_models(cfg: Dict) -> Check:
    backend = cfg["model"]["backend"]
    if backend == "synthetic":
        return Check("Pose model", True, "synthetic backend (simulated students, demo/test only)")
    from .pose import model_files
    preset = cfg["model"]["preset"]
    files = model_files(project_path(cfg["model"]["models_dir"]), preset)
    missing = [str(p.relative_to(project_path("."))) if p.is_relative_to(project_path(".")) else str(p)
               for p in files.values() if not p.is_file() or p.stat().st_size == 0]
    if missing:
        return Check("Pose model", False, f"preset '{preset}': missing {', '.join(missing)}",
                     f"Run once with internet: python download_models.py --preset {preset}")
    return Check("Pose model", True, f"preset '{preset}' on {cfg['model']['device']} ({len(files)} file(s) present)")


def check_storage(cfg: Dict, min_free_mb: float = MIN_FREE_MB) -> Check:
    db = project_path(cfg["storage"]["database"])
    folder = db.parent
    try:
        folder.mkdir(parents=True, exist_ok=True)
        probe = folder / ".write_test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as e:
        return Check("Storage", False, f"cannot write to {folder}: {e}", "Choose a writable storage.database path.")
    free_mb = shutil.disk_usage(folder).free / 1e6
    if free_mb < min_free_mb:
        return Check("Storage", False, f"only {free_mb:.0f} MB free in {folder}",
                     f"Free at least {min_free_mb} MB of disk space.")
    return Check("Storage", True, f"{db.name} in {folder} ({free_mb / 1000:.1f} GB free)")


def camera_inputs(cfg: Dict) -> List:
    cams = cfg.get("cameras") or []
    return [c.get("input") for c in cams] if cams else [cfg["source"]["input"]]


def check_calibration(cfg: Dict) -> Optional[Check]:
    """Warn (never block) when 2-3 cameras are not all calibrated: their people cannot be matched, so
    the session uses the front camera's count only instead of adding the cameras (double counting)."""
    cams = cfg.get("cameras") or []
    if len(cams) < 2:
        return None
    missing = [i + 1 for i, c in enumerate(cams) if c.get("homography") is None and not c.get("room_points")]
    if not missing:
        return None
    which = ", ".join(str(i) for i in missing)
    return Check("Camera fusion", False,
                 f"{len(cams)} cameras, but camera {which} {'is' if len(missing) == 1 else 'are'} not calibrated: "
                 "students cannot be matched across cameras, so the class numbers use the front camera only "
                 "(the others are not added, which would count students twice)",
                 "To fuse the cameras: calibrate each with calibrate_camera.py and list them with their "
                 "room_points in config.yaml, then start without --camera.", fatal=False)


def _quiet_opencv(cv2) -> None:
    """OpenCV prints long backend warnings for a missing webcam; our own message says what to do."""
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except Exception:
        pass


def _default_opener(src):
    import cv2
    _quiet_opencv(cv2)
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return cv2.VideoCapture(int(src))
    if isinstance(src, str) and "://" not in src:
        return cv2.VideoCapture(str(project_path(src)))
    return cv2.VideoCapture(src)


def _kind(src) -> str:
    if isinstance(src, int) or (isinstance(src, str) and src.isdigit()):
        return "webcam"
    if isinstance(src, str) and "://" in src:
        return "stream"
    return "file"


def probe_camera(src, approved: Sequence[str], opener: Callable = None, timeout_s: float = 10.0,
                 clock=time.monotonic) -> Check:
    """Open one source and read one frame (kept in memory, then dropped)."""
    label = f"Camera {src}"
    kind = _kind(src)
    if src is None or src == "":
        return Check(label, False, "no input set", "Pass --camera 0 (webcam) or set source.input in config.yaml.")
    hosts = []
    if kind == "stream":
        try:
            hosts = netaudit.check_camera_inputs([src], approved)
        except netaudit.UnapprovedCameraError as e:
            return Check(label, False, str(e), "Add the camera's LAN address to privacy.approved_camera_hosts.")
    if kind == "file" and not project_path(str(src)).is_file():
        return Check(label, False, f"video file not found: {project_path(str(src))}", "Check the path.")
    opener = opener or _default_opener
    with privacy.guard(hosts + sorted(netaudit.resolve_hosts(hosts)) if hosts else [], active=bool(hosts)):
        cap = opener(src)
        try:
            if not cap.isOpened():
                return Check(label, False, f"{kind} could not be opened", _open_hint(kind))
            start, ok, frame = clock(), False, None
            while clock() - start < timeout_s:
                ok, frame = cap.read()
                if ok and frame is not None:
                    break
                time.sleep(0.05)
            if not ok or frame is None:
                return Check(label, False, f"{kind} opened but sent no frame within {timeout_s:.0f} s",
                             _open_hint(kind))
            h, w = frame.shape[:2]
            del frame                                   # never kept, never saved
            fps = 0.0
            try:
                import cv2
                fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            except Exception:
                pass
            fps_txt = f", {fps:.0f} fps" if fps > 0 else ""
            return Check(label, True, f"{kind} {w}x{h}{fps_txt}")
        finally:
            cap.release()


def _open_hint(kind: str) -> str:
    if kind == "webcam":
        return ("Close other apps using the camera (Zoom, Photo Booth). On a Mac allow camera access for "
                "Terminal: System Settings > Privacy & Security > Camera. Try --camera 1 for an external webcam.")
    if kind == "stream":
        return "Check the camera is on the same network, the rtsp:// address, user name and password."
    return "Check the file plays in a video player."


def run_checks(config_path: Optional[str] = None, overrides: Optional[Dict] = None, opener: Callable = None,
               probe_timeout_s: float = 10.0):
    """All checks in order. Returns (checks, cfg or None). Cameras are probed only if the config is valid."""
    checks = [check_python()]
    c, cfg = check_config(config_path, overrides)
    checks.append(c)
    if cfg is None:
        return checks, None
    w = check_unknown_settings(config_path)
    if w is not None:
        checks.append(w)
    checks.append(check_models(cfg))
    checks.append(check_storage(cfg))
    cal = check_calibration(cfg)
    if cal is not None:
        checks.append(cal)
    if cfg["model"]["backend"] != "synthetic":
        approved = cfg["privacy"].get("approved_camera_hosts") or []
        for src in camera_inputs(cfg):
            checks.append(probe_camera(src, approved, opener=opener, timeout_s=probe_timeout_s))
    return checks, cfg


def ready(checks: Sequence[Check]) -> bool:
    return all(c.ok or not c.fatal for c in checks)


def format_checks(checks: Sequence[Check]) -> str:
    lines = []
    for c in checks:
        lines.append(f"  [{c.status:4}] {c.name}: {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"         -> {c.fix}")
    return "\n".join(lines)

