"""Load config.yaml and resolve paths relative to the project folder."""

from __future__ import annotations

import copy
import difflib
from functools import lru_cache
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
    cfg = read_yaml(cfg_path)
    if overrides:
        cfg = merge(cfg, overrides)
    if validate:
        problems = validate_config(cfg)
        if problems:
            raise ConfigError("config.yaml has problems:\n  - " + "\n  - ".join(problems))
    return cfg


def read_yaml(cfg_path: Path) -> Dict[str, Any]:
    """Read a config file. A YAML mistake becomes a ConfigError naming the line and column, in
    words a teacher can act on, instead of a PyYAML traceback."""
    with open(cfg_path, "r", encoding="utf-8") as f:
        text = f.read()
    if "\t" in text:
        line = text[:text.index("\t")].count("\n") + 1
        raise ConfigError(f"{cfg_path.name} line {line}: a Tab character is used for indenting. "
                          "YAML needs spaces: replace the Tab with spaces.")
    try:
        cfg = yaml.safe_load(text)
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" line {mark.line + 1}, column {mark.column + 1}" if mark is not None else ""
        what = getattr(e, "problem", None) or str(e).splitlines()[0]
        raise ConfigError(f"{cfg_path.name}{where}: {what}. Check the indentation (spaces, same depth as the "
                          "lines around it), the colon after each name, and matching quotes.") from None
    if cfg is None:
        raise ConfigError(f"{cfg_path.name} is empty. Copy config.yaml from the project folder and edit it.")
    if not isinstance(cfg, dict):
        raise ConfigError(f"{cfg_path.name} must be a list of 'name: value' settings, not a single "
                          f"{type(cfg).__name__}.")
    return cfg


@lru_cache(maxsize=1)
def _reference() -> Dict[str, Any]:
    """The shipped config.yaml: every known setting and its expected kind of value."""
    try:
        with open(DEFAULT_CONFIG, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except (OSError, yaml.YAMLError):
        return {}


def reference_config() -> Dict[str, Any]:
    return copy.deepcopy(_reference())


# Settings the program reads directly: missing ones would otherwise stop it with a bare KeyError.
REQUIRED = [("source", "input"), ("source", "label"), ("source", "process_fps"),
            ("model", "backend"), ("model", "preset"), ("model", "device"), ("model", "models_dir"),
            ("privacy", "min_group_size"), ("privacy", "block_network"),
            ("storage", "database"), ("zones", "back_until"), ("zones", "middle_until")]
REQUIRED_SECTIONS_ALL_KEYS = ("features",)   # every shipped features.* setting is read directly


def unknown_settings(file_cfg: Dict[str, Any], reference: Optional[Dict[str, Any]] = None) -> list:
    """Names in a config FILE that the program does not know (usually typos, which would otherwise
    be ignored silently and the default used). Returns warnings with a 'did you mean' hint."""
    ref = _reference() if reference is None else reference
    if not ref or not isinstance(file_cfg, dict):
        return []
    out = []
    for key, val in file_cfg.items():
        if key not in ref:
            out.append(_unknown(str(key), list(ref)))
            continue
        sub_ref = ref[key]
        if isinstance(val, dict) and isinstance(sub_ref, dict) and sub_ref:
            for k2 in val:
                if k2 not in sub_ref:
                    out.append(_unknown(f"{key}.{k2}", [f"{key}.{n}" for n in sub_ref]))
    return out


def _unknown(name: str, known: list) -> str:
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.75)
    hint = f" Did you mean '{close[0]}'?" if close else ""
    return f"unknown setting '{name}' is ignored.{hint}"


def _type_problems(cfg: Dict[str, Any], ref: Dict[str, Any]) -> list:
    """A setting whose shipped value is a number or true/false must stay one (e.g. 'high' for
    features.head_up_ratio would otherwise fail deep inside the pipeline)."""
    p = []
    for sec, sub in ref.items():
        if not isinstance(sub, dict) or not isinstance(cfg.get(sec), dict):
            continue
        for k, rv in sub.items():
            if k not in cfg[sec] or cfg[sec][k] is None or rv is None:
                continue
            v = cfg[sec][k]
            if isinstance(rv, bool):
                if not isinstance(v, bool):
                    p.append(f"{sec}.{k} must be true or false (got {v!r})")
            elif _num(rv) and not _num(v):
                p.append(f"{sec}.{k} must be a number (got {v!r})")
    return p


def _missing(cfg: Dict[str, Any], ref: Dict[str, Any]) -> list:
    p = []
    for sec, key in REQUIRED:
        if not isinstance(cfg.get(sec), dict):
            if (sec, "missing") not in p:
                p.append((sec, "missing"))
        elif key not in cfg[sec]:
            p.append((f"{sec}.{key}", "missing"))
    for sec in REQUIRED_SECTIONS_ALL_KEYS:
        if not isinstance(cfg.get(sec), dict):
            p.append((sec, "missing"))
        else:
            p.extend((f"{sec}.{k}", "missing") for k in (ref.get(sec) or {}) if k not in cfg[sec])
    out = []
    for name, _ in p:
        shipped = _dig(ref, name.split("."))
        example = f" (shipped value: {shipped!r})" if shipped is not None and not isinstance(shipped, dict) else ""
        kind = "section" if "." not in name else "setting"
        out.append(f"required {kind} '{name}' is missing{example}; copy it from the project's config.yaml")
    return out


def _num(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def validate_config(cfg: Dict[str, Any]) -> list:
    """Return a list of human-readable problems (empty = OK). Checks what would otherwise fail
    late or silently: privacy settings, model choice, cameras, calibration, audio."""
    if not isinstance(cfg, dict):
        return ["the configuration must be a set of 'name: value' settings"]
    ref = _reference()
    p = _missing(cfg, ref) if ref else []
    if p:            # later checks would only repeat the same gap
        return p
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
    th = get("model", "cpu_threads")
    if th is not None and th not in ("all", "default") and not (isinstance(th, int) and not isinstance(th, bool) and th >= 1):
        p.append(f"model.cpu_threads must be \"all\", \"default\" or a whole number >= 1 (got {th!r})")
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
    p.extend(_type_problems(cfg, ref))   # after the specific checks, so their wording wins
    seen, out = set(), []
    for msg in p:            # one message per setting (a type error and a range error say the same)
        key = msg.split()[0]
        if key not in seen:
            seen.add(key)
            out.append(msg)
    return out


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
