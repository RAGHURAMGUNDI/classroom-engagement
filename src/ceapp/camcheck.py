"""Camera health check: watch each camera for a few seconds before class.

    check-cameras                         # cameras from config.yaml, 10 s each
    check-cameras --camera 0 --camera rtsp://192.168.1.50/stream1 --seconds 20
    python check_cameras.py ...           # same without installing the command

run_class reads ONE frame per camera to see that it opens. This goes further: it reads frames for
--seconds and reports, per camera, the frame rate actually received, the longest gap between two
frames, the picture size, and whether the picture is too dark (lens covered, lights off) or frozen
(the camera keeps sending the same picture). Frames stay in memory only and are dropped at once:
only these numbers are printed, nothing is saved. Network cameras must pass the same allowlist
as the session (privacy.approved_camera_hosts, private LAN addresses only).

Exit code: 0 = every camera OK (warnings allowed), 2 = a camera failed or the config is wrong.
"""

from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence

import numpy as np

from . import netaudit, privacy, readiness
from .config import ConfigError, load_config, project_path

DARK_MEAN = 15.0          # mean grey level (0-255) below this = too dark to see students
FROZEN_DIFF = 0.5         # mean absolute change between frames below this = same picture
FROZEN_MIN_S = 3.0        # ... for at least this long counts as frozen
MAX_GAP_S = 2.0           # a longer pause between two frames would leave holes in a minute


@dataclass
class Health:
    source: str
    kind: str
    frames: int = 0
    seconds: float = 0.0
    longest_gap_s: float = 0.0
    size: Optional[tuple] = None
    mean_level: Optional[float] = None
    frozen_s: float = 0.0
    error: str = ""
    problems: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    @property
    def fps(self) -> float:
        return self.frames / self.seconds if self.seconds > 0 else 0.0

    @property
    def status(self) -> str:
        return "FAIL" if (self.error or self.problems) else ("WARN" if self.warnings else "OK")


def _small_grey(frame) -> np.ndarray:
    """A tiny grey version of the frame, for the brightness and frozen tests only (in memory)."""
    f = np.asarray(frame)
    if f.ndim == 3:
        f = f.mean(axis=2)
    return f[::8, ::8].astype(np.float32)


def watch(src, seconds: float = 10.0, need_fps: float = 2.0, approved: Sequence[str] = (),
          opener: Callable = None, clock=time.monotonic, sleep=time.sleep) -> Health:
    kind = readiness._kind(src)
    h = Health(str(src), kind)
    if src is None or src == "":
        h.error = "no input set"
        return h
    hosts: List[str] = []
    if kind == "stream":
        try:
            hosts = netaudit.check_camera_inputs([src], approved)
        except netaudit.UnapprovedCameraError as e:
            h.error = str(e)
            return h
    if kind == "file" and not project_path(str(src)).is_file():
        h.error = f"video file not found: {project_path(str(src))}"
        return h
    opener = opener or readiness._default_opener
    with privacy.guard(hosts + sorted(netaudit.resolve_hosts(hosts)) if hosts else [], active=bool(hosts)):
        cap = opener(src)
        try:
            if not cap.isOpened():
                h.error = f"{kind} could not be opened"
                return h
            start = clock()
            last_t, prev, still_since, levels = start, None, None, []
            while clock() - start < seconds:
                ok, frame = cap.read()
                now = clock()
                if not ok or frame is None:
                    if kind == "file":
                        break                      # end of a test video
                    sleep(0.05)
                    continue
                h.frames += 1
                h.longest_gap_s = max(h.longest_gap_s, now - last_t)
                last_t = now
                if h.size is None:
                    h.size = tuple(int(v) for v in np.asarray(frame).shape[:2][::-1])   # (width, height)
                g = _small_grey(frame)
                del frame                          # never kept, never saved
                levels.append(float(g.mean()))
                if prev is not None and float(np.abs(g - prev).mean()) < FROZEN_DIFF:
                    still_since = still_since if still_since is not None else now
                    h.frozen_s = max(h.frozen_s, now - still_since)
                else:
                    still_since = None
                prev = g
            h.seconds = max(clock() - start, 1e-9)
            if h.frames:
                h.longest_gap_s = max(h.longest_gap_s, h.seconds - (last_t - start))
                h.mean_level = float(np.mean(levels))
        finally:
            cap.release()
    _judge(h, need_fps)
    return h


def _judge(h: Health, need_fps: float) -> None:
    if h.error:
        return
    if h.frames == 0:
        h.problems.append(f"no frame in {h.seconds:.0f} s")
        return
    if h.kind != "file":
        if h.fps < need_fps:
            h.problems.append(f"only {h.fps:.1f} frames/s received; the session analyses {need_fps:g}/s")
        if h.longest_gap_s > MAX_GAP_S:
            h.warnings.append(f"a {h.longest_gap_s:.1f} s pause between frames (network or USB hiccup)")
    if h.mean_level is not None and h.mean_level < DARK_MEAN:
        h.warnings.append("picture is very dark (lens covered, cap on, or lights off?)")
    if h.frozen_s >= FROZEN_MIN_S and h.kind != "file":
        h.warnings.append(f"picture did not change for {h.frozen_s:.0f} s (frozen camera or a still image?)")


def _hint(h: Health) -> str:
    if h.status == "OK":
        return ""
    if h.error and "not found" in h.error:
        return "Check the path (relative paths start from the project folder)."
    if h.error and "approved" in h.error:
        return "Add the camera's LAN address to privacy.approved_camera_hosts in config.yaml."
    if h.error or h.problems:
        return readiness._open_hint(h.kind)
    return "Check the camera's view and the room lights, then run this again."


def format_health(h: Health) -> str:
    if h.error:
        line = f"  [FAIL] Camera {h.source}: {h.error}"
    else:
        size = f"{h.size[0]}x{h.size[1]}" if h.size else "no picture"
        speed = "" if h.kind == "file" else f", {h.fps:.1f} frames/s, longest pause {h.longest_gap_s:.1f} s"
        line = f"  [{h.status:4}] Camera {h.source}: {h.kind} {size}{speed} ({h.frames} frames in {h.seconds:.0f} s)"
    notes = h.problems + h.warnings
    out = [line] + [f"         ! {n}" for n in notes]
    hint = _hint(h)
    if hint:
        out.append(f"         -> {hint}")
    return "\n".join(out)


def parse_args(argv: Optional[List[str]] = None):
    ap = argparse.ArgumentParser(prog="check-cameras", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--camera", action="append", help="webcam number or rtsp:// address; repeat for 2-3 cameras. "
                                                      "Default: the cameras in config.yaml")
    ap.add_argument("--seconds", type=float, default=10.0, help="how long to watch each camera (default 10)")
    ap.add_argument("--config", help="config file (default: config.yaml)")
    return ap.parse_args(argv)


def main(argv: Optional[List[str]] = None, opener: Callable = None, clock=time.monotonic,
         sleep=time.sleep) -> int:
    args = parse_args(argv)
    try:
        cfg = load_config(args.config)
    except (ConfigError, FileNotFoundError) as e:
        print(f"Config problem: {e}")
        return 2
    sources = list(args.camera) if args.camera else readiness.camera_inputs(cfg)
    approved = cfg["privacy"].get("approved_camera_hosts") or []
    need = float(cfg["source"].get("process_fps") or 2.0)
    print(f"Watching {len(sources)} camera(s) for {args.seconds:g} s each (nothing is saved)...")
    results = []
    try:
        for src in sources:
            h = watch(src, args.seconds, need, approved, opener=opener, clock=clock, sleep=sleep)
            results.append(h)
            print(format_health(h))
    except KeyboardInterrupt:
        print("\nStopped.")
        return 2
    bad = [h for h in results if h.status == "FAIL"]
    if bad:
        print(f"\n{len(bad)} camera(s) not ready. Fix the lines marked FAIL and run check-cameras again.")
        return 2
    warn = [h for h in results if h.status == "WARN"]
    print("\nAll cameras send pictures." + (" Look at the warnings above before class." if warn else ""))
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
