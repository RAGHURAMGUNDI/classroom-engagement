"""Load config.yaml and resolve paths relative to the project folder."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Optional

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "config.yaml"


class ConfigError(ValueError):
    pass


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None,
                validate: bool = True) -> Dict[str, Any]:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = merge(cfg, overrides)
    if validate:
        problems = validate_config(cfg)
        if problems:
            raise ConfigError("config.yaml has problems:\n  - " + "\n  - ".join(problems))
    return cfg


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_config(cfg: Dict[str, Any]) -> list:
    """Return a list of human-readable problems (empty = OK). Checks what would otherwise fail
    late or silently: privacy settings, model choice, cameras, calibration, audio."""
    p = []
    get = lambda *ks: _dig(cfg, ks)
    k = get("privacy", "min_group_size")
    if not (isinstance(k, int) and k >= 2):
        p.append(f"privacy.min_group_size must be an integer >= 2 (got {k!r}); 5 or more is recommended")
    r = get("privacy", "retention_days")
    if r is not None and not (_num(r) and r > 0):
        p.append(f"privacy.retention_days must be a positive number or null (got {r!r})")
    hosts = get("privacy", "approved_camera_hosts")
    if hosts is not None and not (isinstance(hosts, list) and all(isinstance(h, str) for h in hosts)):
        p.append("privacy.approved_camera_hosts must be a list of IP addresses or LAN host names")
    if get("model", "backend") not in ("rtmlib", "synthetic"):
        p.append(f"model.backend must be 'rtmlib' or 'synthetic' (got {get('model', 'backend')!r})")
    if get("model", "preset") not in ("lightweight", "balanced", "crowded"):
        p.append(f"model.preset must be lightweight, balanced or crowded (got {get('model', 'preset')!r})")
    if get("model", "device") not in ("cpu", "cuda", "mps"):
        p.append(f"model.device must be cpu, cuda or mps (got {get('model', 'device')!r})")
    fps = get("source", "process_fps")
    if fps is not None and not (_num(fps) and 0 < fps <= 30):
        p.append(f"source.process_fps must be between 0 and 30 (got {fps!r})")
    if not isinstance(get("teacher", "consent") if get("teacher", "consent") is not None else False, bool):
        p.append("teacher.consent must be true or false")
    cams = cfg.get("cameras") or []
    max_cams = int((cfg.get("fusion") or {}).get("max_cameras", 3))
    if len(cams) > max_cams:
        p.append(f"{len(cams)} cameras configured; the deployment supports at most {max_cams} (1 = single camera, "
                 "2 = recommended, 3 = large halls). fusion.max_cameras can be raised only for research runs.")
    for i, c in enumerate(cams):
        if not isinstance(c, dict):
            p.append(f"cameras[{i}] must be a mapping")
            continue
        if c.get("role", "front") not in ("front", "aux"):
            p.append(f"cameras[{i}].role must be 'front' or 'aux'")
        h = c.get("homography")
        if h is not None and not (isinstance(h, list) and len(h) == 3 and all(isinstance(r_, list) and len(r_) == 3
                                                                               for r_ in h)):
            p.append(f"cameras[{i}].homography must be a 3x3 list")
        rp = c.get("room_points")
        if rp is not None:
            im, rm = rp.get("image", []), rp.get("room", [])
            if len(im) != len(rm) or len(im) < 4:
                p.append(f"cameras[{i}].room_points needs >= 4 matching image/room points (6+ recommended)")
        off = c.get("time_offset_s")
        if off is not None and not _num(off):
            p.append(f"cameras[{i}].time_offset_s must be a number of seconds")
    for i, reg in enumerate(get("accessibility", "exclude_regions") or []):
        if not (isinstance(reg, list) and len(reg) in (4, 5) and all(_num(v) for v in reg)):
            p.append(f"accessibility.exclude_regions[{i}] must be [x0,y0,x1,y1] or [cam,x0,y0,x1,y1]")
    a = cfg.get("audio") or {}
    if a.get("enabled"):
        if not a.get("approved"):
            p.append("audio.enabled is true but audio.approved is not: audio needs institutional approval first")
        if a.get("vad") not in ("energy", "webrtc", "silero"):
            p.append(f"audio.vad must be energy, webrtc or silero (got {a.get('vad')!r})")
        chans = a.get("channels") or {}
        if not chans:
            p.append("audio.channels must name at least one approved microphone channel")
        for name in chans:
            if name not in ("instructor", "classroom"):
                p.append(f"audio.channels: unknown channel '{name}' (use instructor and/or classroom)")
    return p


def _dig(d, keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def merge(base: Dict[str, Any], extra: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = v
    return out


def project_path(p: str) -> Path:
    """Relative paths in config.yaml are relative to the project folder."""
    path = Path(p).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path
