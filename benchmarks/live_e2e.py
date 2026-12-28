"""End-to-end live test: real recordings play as live RTSP cameras and the UNCHANGED app runs on them
for a lecture-like stretch (default 10 minutes), reading with its newest-frame reader (LatestFrameCapture).

What it measures (numbers only, nothing about any person; no frame is ever written to disk):
  * delay behind live: every published frame carries its publish time as a small black/white bar code in
    the top-left corner. When the app starts analysing a frame, the bar code is read and
    delay = now - publish time. This includes encoding, the RTSP server, decoding and any wait in the app.
    (A real IP camera adds its own encoding delay on top, typically a few hundred ms.)
  * skipped frames: frames the newest-frame reader replaced before the app used them (by design when the
    app analyses 2 frames per second of a 25 fps camera), plus frames the camera sent that never arrived.
  * crashes and camera drops: the app runs in its own process; its exit code, any exception, reconnects
    and outage seconds are recorded. Optionally one camera is switched off for a while mid-run.

    python benchmarks/live_e2e.py run --videos a.mp4 b.mp4 --mediamtx "./mediamtx mediamtx.yml" \
        --minutes 10 --outage-at 300 --outage-s 20 --out results/live_e2e

Sub-commands `publish` and `app` are used internally by `run` (each in its own process).
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

BITS = 32           # publish time in ms, modulo 2**32 (wraps every ~49 days; unwrapped against "now")
CELL = 12           # pixels per bit (survives H.264 compression)
ROWS = 2            # row 0: the bits; row 1: the same bits inverted, as a check


# ------------------------------------------------------------------------------------- bar code

def stamp(frame: np.ndarray, ms: int) -> np.ndarray:
    """Write `ms` (int) into the top-left corner of `frame` in place and return it."""
    v = int(ms) % (1 << BITS)
    for b in range(BITS):
        bit = (v >> (BITS - 1 - b)) & 1
        x = b * CELL
        frame[0:CELL, x:x + CELL] = 255 if bit else 0
        frame[CELL:2 * CELL, x:x + CELL] = 0 if bit else 255
    return frame


def read_stamp(frame: np.ndarray, now_ms: Optional[int] = None) -> Optional[int]:
    """Read the publish time back (ms since the epoch), or None if the code is not readable.

    Only the centre of each cell is used; the inverted row must agree with the first row bit by bit."""
    if frame is None or frame.shape[0] < ROWS * CELL or frame.shape[1] < BITS * CELL:
        return None
    m = CELL // 4
    v = 0
    for b in range(BITS):
        x = b * CELL
        top = float(frame[m:CELL - m, x + m:x + CELL - m].mean())
        bot = float(frame[CELL + m:2 * CELL - m, x + m:x + CELL - m].mean())
        if abs(top - bot) < 60:          # unreadable or not a stamp
            return None
        v = (v << 1) | (1 if top > bot else 0)
    if now_ms is None:
        now_ms = int(time.time() * 1000)
    period = 1 << BITS
    base = now_ms - (now_ms % period)
    cand = [base + v - period, base + v, base + v + period]
    return min(cand, key=lambda c: abs(now_ms - c))


def blank_stamp(frame: np.ndarray) -> None:
    """Grey out the bar code so the models never see it."""
    frame[0:ROWS * CELL, 0:BITS * CELL] = 127


# ------------------------------------------------------------------------------------- summary

def percentile(v: Sequence[float], q: float) -> Optional[float]:
    return round(float(np.percentile(np.asarray(v, float), q)), 3) if len(v) else None


def summarise_delays(samples: List[Dict], n_cams: int, limit_s: float = 2.0) -> Dict:
    """samples: {"t": seconds since start, "cam": i, "delay_s": float or None (unreadable)}.
    Returns per-camera and per-minute aggregates and whether the delay stayed under `limit_s`."""
    out = {"limit_s": limit_s, "per_camera": [], "per_minute": []}
    for i in range(n_cams):
        d = [s["delay_s"] for s in samples if s["cam"] == i and s["delay_s"] is not None]
        bad = sum(1 for s in samples if s["cam"] == i and s["delay_s"] is None)
        out["per_camera"].append({"camera": i, "analysed_frames": len(d) + bad, "unreadable_stamps": bad,
                                  "delay_s_median": percentile(d, 50), "delay_s_p95": percentile(d, 95),
                                  "delay_s_p99": percentile(d, 99), "delay_s_max": round(max(d), 3) if d else None,
                                  "over_limit_frames": sum(1 for x in d if x >= limit_s)})
    minutes = sorted({int(s["t"] // 60) for s in samples})
    for m in minutes:
        row = {"minute": m}
        for i in range(n_cams):
            d = [s["delay_s"] for s in samples if s["cam"] == i and int(s["t"] // 60) == m and s["delay_s"] is not None]
            row[f"cam{i}_n"] = len(d)
            row[f"cam{i}_median_s"] = percentile(d, 50)
            row[f"cam{i}_max_s"] = round(max(d), 3) if d else None
        out["per_minute"].append(row)
    all_d = [s["delay_s"] for s in samples if s["delay_s"] is not None]
    out["overall_max_s"] = round(max(all_d), 3) if all_d else None
    out["overall_p95_s"] = percentile(all_d, 95)
    out["stayed_under_limit"] = bool(all_d) and max(all_d) < limit_s
    return out


# ------------------------------------------------------------------------------------- publisher

def publish(video: str, url: str, max_width: int = 1280) -> None:
    """Play `video` in a loop at its own frame rate as a live RTSP camera, each frame stamped with the
    time it was sent. Frames go straight from the file to FFmpeg's input pipe (nothing is saved)."""
    import cv2
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    ok, fr = cap.read()
    if not ok:
        raise SystemExit(f"cannot read {video}")
    h, w = fr.shape[:2]
    if w > max_width:
        h, w = int(round(h * max_width / w / 2) * 2), max_width
    ff = subprocess.Popen(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                           "-s", f"{w}x{h}", "-framerate", f"{fps}", "-i", "-", "-an", "-c:v", "libx264",
                           "-preset", "ultrafast", "-tune", "zerolatency", "-bf", "0", "-g", str(int(round(fps))),
                           "-pix_fmt", "yuv420p", "-f", "rtsp", "-rtsp_transport", "tcp", url],
                          stdin=subprocess.PIPE)
    t0, n = time.monotonic(), 0
    try:
        while True:
            if not ok:                               # loop the recording
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, fr = cap.read()
                if not ok:
                    break
            if fr.shape[1] != w:
                fr = cv2.resize(fr, (w, h), interpolation=cv2.INTER_AREA)
            wait = t0 + n / fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            stamp(fr, int(time.time() * 1000))
            ff.stdin.write(fr.tobytes())
            n += 1
            ok, fr = cap.read()
    except (BrokenPipeError, KeyboardInterrupt):
        pass
    finally:
        try:
            ff.stdin.close()
        except Exception:
            pass
        ff.terminate()


# ------------------------------------------------------------------------------------- app run

def app(config: str, out: str, limit_s: float) -> int:
    """Run the app's own pipeline.run on the live cameras, measuring delay at the moment each frame
    is handed to the pose model. Writes aggregate JSON only."""
    from ceapp import pipeline
    from ceapp.config import load_config
    import sqlite3

    cfg = load_config(overrides=json.loads(Path(config).read_text()))
    readers: List = []                       # every LatestFrameCapture the app opened (re-opened after drops)
    orig_open = pipeline._open_one

    def opener(src, latest_frame=True):
        cap, kind = orig_open(src, latest_frame)
        readers.append((str(src), cap))
        return cap, kind
    pipeline._open_one = opener

    samples: List[Dict] = []
    start = [None]
    src_state: List[Dict] = []               # open_sources' own outage counters
    which_cam: Dict[int, int] = {}           # id(frame) -> camera index, for the frames last delivered
    orig_sources = pipeline.open_sources

    def sources(*a, **k):
        it, kind = orig_sources(*a, **k)
        src_state.append(it.state)

        class Tagged:
            state = it.state

            def __iter__(self):
                for t, frames in it:
                    which_cam.clear()
                    which_cam.update({id(f): i for i, f in enumerate(frames) if f is not None})
                    yield t, frames

            def close(self):          # the pipeline closes its source at the end; pass that on
                it.close()
        return Tagged(), kind
    pipeline.open_sources = sources
    orig_build = pipeline.build_pose

    def build(*a, **k):
        real = orig_build(*a, **k)

        class Timed:
            def __getattr__(self, name):
                return getattr(real, name)

            def __call__(self, fr, *args, **kw):
                now = time.time()
                start[0] = start[0] or now
                cam = which_cam.get(id(fr), -1)
                sent = read_stamp(fr, int(now * 1000))
                samples.append({"t": now - start[0], "cam": cam,
                                "delay_s": None if sent is None else round(now - sent / 1000.0, 4)})
                blank_stamp(fr)
                return real(fr, *args, **kw)
        return Timed()
    pipeline.build_pose = build

    err, sid, t0 = None, None, time.time()
    try:
        sid = pipeline.run(cfg, quiet=True)
    except Exception as e:                 # reported, not hidden
        err = f"{type(e).__name__}: {e}"
    wall = time.time() - t0
    rows = []
    if sid is not None:
        con = sqlite3.connect(cfg["storage"]["database"])
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT minute, fps, latency_ms_mean, latency_ms_p95, people_mean, "
                                            "camera_dropout_s FROM minutes WHERE session_id=? ORDER BY minute", (sid,))]
    per_src: Dict[str, Dict] = {}
    for src, cap in readers:
        st = cap.stats() if hasattr(cap, "stats") else {}
        agg = per_src.setdefault(src, {"opened": 0, "received": 0, "given": 0, "skipped_by_newest_frame_reader": 0})
        agg["opened"] += 1
        agg["received"] += st.get("received", 0)
        agg["given"] += st.get("given", 0)
        agg["skipped_by_newest_frame_reader"] += st.get("skipped", 0)
    res = {"error": err, "session_saved": sid is not None, "wall_s": round(wall, 1),
           "minutes_saved": len(rows), "minutes": rows,
           "readers": [dict(camera=i, open_attempts=v["opened"], **{k: v[k] for k in v if k != "opened"})
                       for i, v in enumerate(per_src.values())],
           "reconnects_per_camera": list(src_state[0].get("reconnects", [])) if src_state else None,
           "outage_s_per_camera": [round(x, 1) for x in src_state[0].get("dropout_s", [])] if src_state else None,
           "reader_threads_left_running": sum(1 for _, c in readers if getattr(c, "reader_alive", False)),
           "delay": summarise_delays(samples, len(cfg["cameras"]), limit_s)}
    Path(out).write_text(json.dumps(res, indent=1))
    return 0 if err is None else 1


# ------------------------------------------------------------------------------------- orchestration

def private_ip() -> str:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    finally:
        s.close()


def wait_readable(url: str, tries: int = 60) -> bool:
    for _ in range(tries):
        r = subprocess.run(["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-show_entries", "stream=codec_name",
                            "-of", "csv=p=0", url], capture_output=True, text=True, timeout=20)
        if r.stdout.strip():
            return True
        time.sleep(0.5)
    return False


def run(a) -> int:
    from common import hardware_report
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp())
    ip = private_ip()
    log = open(work / "mediamtx.log", "w")
    server = subprocess.Popen(shlex.split(a.mediamtx), stdout=log, stderr=subprocess.STDOUT)
    pubs: Dict[int, subprocess.Popen] = {}

    def start_pub(i):
        pubs[i] = subprocess.Popen([sys.executable, __file__, "publish", "--video", a.videos[i],
                                    "--url", f"rtsp://127.0.0.1:8554/cam{i}", "--max-width", str(a.max_width)])

    def stop_pub(i):
        p = pubs.pop(i)
        p.terminate()
        p.wait(timeout=20)

    events, rc, ready, res = [], None, [], {}
    try:
        time.sleep(2)
        for i in range(len(a.videos)):
            start_pub(i)
        ready = [wait_readable(f"rtsp://{ip}:8554/cam{i}") for i in range(len(a.videos))]
        cfg = {"cameras": [{"input": f"rtsp://{ip}:8554/cam{i}", "role": "front" if i == 0 else "aux"}
                           for i in range(len(a.videos))],
               "privacy": {"approved_camera_hosts": [ip], "retention_days": None},
               "model": {"backend": "rtmlib", "preset": a.preset, "device": "cpu"},
               "source": {"label": "live e2e test", "process_fps": a.process_fps, "max_minutes": a.minutes,
                          "reconnect_timeout_s": 60},
               "storage": {"database": str(work / "live.db")}}
        (work / "cfg.json").write_text(json.dumps(cfg))
        t0 = time.time()
        p = subprocess.Popen([sys.executable, __file__, "app", "--config", str(work / "cfg.json"),
                              "--out", str(work / "app.json"), "--limit-s", str(a.limit_s)])
        outage_done = a.outage_at <= 0 or len(a.videos) < 2
        while p.poll() is None:
            el = time.time() - t0
            if not outage_done and el >= a.outage_at:
                stop_pub(1)
                events.append({"t_s": round(el, 1), "event": "camera 2 publisher stopped (simulated outage)"})
                time.sleep(a.outage_s)
                start_pub(1)
                events.append({"t_s": round(time.time() - t0, 1), "event": "camera 2 publisher restarted"})
                outage_done = True
            time.sleep(1)
        rc = p.returncode
        res = json.loads((work / "app.json").read_text()) if (work / "app.json").exists() else {
            "error": f"app process ended without output (exit code {rc}: crash)"}
    finally:
        for i in list(pubs):
            stop_pub(i)
        server.terminate()
    res.update({"exit_code": rc, "crashed": rc != 0 or not res.get("session_saved", False),
                "streams_ready_at_start": ready, "events": events,
                "setup": {"minutes": a.minutes, "preset": a.preset, "process_fps": a.process_fps,
                          "cameras": len(a.videos), "videos": [Path(v).name for v in a.videos],
                          "max_width": a.max_width, "footage": a.footage,
                          "outage": None if a.outage_at <= 0 else {"at_s": a.outage_at, "seconds": a.outage_s}},
                "hardware": hardware_report()})
    (out / "live_e2e_results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("minutes",)}, indent=1))
    return 1 if res["crashed"] else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--videos", nargs="+", required=True)
    r.add_argument("--mediamtx", required=True)
    r.add_argument("--minutes", type=float, default=10)
    r.add_argument("--preset", default="lightweight")
    r.add_argument("--process-fps", type=float, default=2)
    r.add_argument("--max-width", type=int, default=1280)
    r.add_argument("--outage-at", type=float, default=300, help="seconds; 0 = no outage")
    r.add_argument("--outage-s", type=float, default=20)
    r.add_argument("--limit-s", type=float, default=2.0, help="pass mark for delay behind live")
    r.add_argument("--footage", default="")
    r.add_argument("--out", default="results/live_e2e")
    pb = sub.add_parser("publish")
    pb.add_argument("--video", required=True); pb.add_argument("--url", required=True)
    pb.add_argument("--max-width", type=int, default=1280)
    pa = sub.add_parser("app")
    pa.add_argument("--config", required=True); pa.add_argument("--out", required=True)
    pa.add_argument("--limit-s", type=float, default=2.0)
    a = ap.parse_args(argv)
    if a.cmd == "publish":
        publish(a.video, a.url, a.max_width)
        return 0
    if a.cmd == "app":
        return app(a.config, a.out, a.limit_s)
    return run(a)


if __name__ == "__main__":
    sys.exit(main())
