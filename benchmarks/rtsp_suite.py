"""Live-CCTV simulation with REAL footage: each video is published as an RTSP stream at its original
frame rate (FFmpeg -re -> MediaMTX), and the unchanged app connects to the streams as it would to
classroom cameras. Runs camera-count scaling per preset, a full-rate run, and impairments
(network delay/jitter, packet loss via tc netem, and a camera disconnect).

    python benchmarks/rtsp_suite.py --videos a.avi b.avi c.avi d.avi --mediamtx ./mediamtx \
        --presets lightweight balanced crowded --seconds 60 --out results/rtsp
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
from common import hardware_report  # noqa: E402


def private_ip():
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    finally:
        s.close()


def probe_fps(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=r_frame_rate,width,height", "-of", "json", str(path)], capture_output=True, text=True).stdout
    st = json.loads(out)["streams"][0]
    n, d = st["r_frame_rate"].split("/")
    return float(n) / float(d), st["width"], st["height"]


class Streams:
    def __init__(self, mediamtx, videos):
        self.videos, self.pubs = videos, {}
        import shlex
        self.log = open(Path(tempfile.gettempdir()) / "mediamtx.log", "w")
        self.server = subprocess.Popen(shlex.split(mediamtx), stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(50):
            try:
                socket.create_connection(("127.0.0.1", 8554), timeout=0.5).close()
                break
            except OSError:
                time.sleep(0.2)

    def publish(self, name, video):
        self.pubs[name] = subprocess.Popen(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", "-re", "-stream_loop", "-1", "-i", str(video), "-an",
             "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-g", "25",
             "-f", "rtsp", "-rtsp_transport", "tcp", f"rtsp://127.0.0.1:8554/{name}"])

    def stop(self, name):
        p = self.pubs.pop(name, None)
        if p:
            p.terminate(); p.wait(timeout=10)

    def close(self):
        for n in list(self.pubs):
            self.stop(n)
        self.server.terminate()


def app_run(ip, names, preset, seconds, process_fps, src_fps, label, workdir, during=None):
    db = Path(workdir) / f"{label}.db"
    cfg = {"cameras": [{"input": f"rtsp://{ip}:8554/{n}", "role": "front" if i == 0 else "aux"} for i, n in enumerate(names)],
           "privacy": {"approved_camera_hosts": [ip], "retention_days": None},
           "model": {"backend": "rtmlib", "preset": preset, "device": "cpu"},
           "source": {"label": label, "process_fps": process_fps, "max_minutes": seconds / 60, "reconnect_timeout_s": 60},
           "storage": {"database": str(db)}, "fusion": {"max_cameras": 8}}
    cp, op = Path(workdir) / f"{label}.json", Path(workdir) / f"{label}_out.json"
    cp.write_text(json.dumps(cfg))
    p = subprocess.Popen([sys.executable, str(ROOT / "benchmarks" / "rtsp_app_run.py"), "--config", str(cp),
                          "--out", str(op), "--source-fps", str(src_fps)])
    if during:
        during()
    p.wait()
    return json.loads(op.read_text()) if op.exists() else {"error": f"no output (exit {p.returncode})"}


def summarise(r, preset, cams, kind, process_fps, note=""):
    mins = [m for m in r.get("minutes", []) if m.get("fps") is not None]
    def mean(k):
        v = [m[k] for m in mins if m.get(k) is not None]
        return round(sum(v) / len(v), 2) if v else None
    fps = mean("fps")
    return {"kind": kind, "preset": preset, "cameras": cams, "process_fps_target": process_fps, "note": note,
            "error": r.get("error"), "analysed_fps_total": fps,
            "analysed_fps_per_camera": round(fps, 2) if fps is not None else None,   # one analysed step = all cameras
            "latency_ms_mean": mean("latency_ms_mean"), "latency_ms_p95": mean("latency_ms_p95"),
            "read_rate_fps": r.get("read_rate_fps"), "lag_end_s": r.get("lag_end_s"),
            "camera_dropout_s": sum((m.get("camera_dropout_s") or 0) for m in mins),
            "people_mean": mean("people_mean"), "frames_missing_per_camera": r.get("frames_missing_per_camera"),
            "frames_repeated_per_camera": r.get("frames_repeated_per_camera"),
            "longest_repeat_run_per_camera": r.get("longest_repeat_run_per_camera"), **{f"res_{k}": v for k, v in (r.get("resources") or {}).items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", nargs="+", required=True); ap.add_argument("--mediamtx", required=True)
    ap.add_argument("--presets", nargs="+", default=["lightweight", "balanced", "crowded"])
    ap.add_argument("--seconds", type=float, default=60); ap.add_argument("--out", default="results/rtsp")
    ap.add_argument("--max-cams", type=int, default=8); ap.add_argument("--footage", default="")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    work = tempfile.mkdtemp()
    ip = private_ip()
    src = [probe_fps(v) for v in a.videos]
    src_fps = src[0][0]
    S = Streams(a.mediamtx, a.videos)
    names = [f"cam{i}" for i in range(a.max_cams)]
    for i, n in enumerate(names):
        S.publish(n, a.videos[i % len(a.videos)])
    # wait until every stream can be read (publishers need a moment to connect)
    for n in names:
        for _ in range(40):
            r = subprocess.run(["ffprobe", "-v", "error", "-rtsp_transport", "tcp", "-show_entries", "stream=codec_name",
                                "-of", "csv=p=0", f"rtsp://{ip}:8554/{n}"], capture_output=True, text=True, timeout=20)
            if r.stdout.strip():
                break
            time.sleep(0.5)
        else:
            print(f"WARNING: stream {n} not readable; MediaMTX log:")
            print((Path(tempfile.gettempdir()) / "mediamtx.log").read_text()[-3000:])
    nreal = len(a.videos)
    runs = []
    try:
        for preset in a.presets:
            counts = [c for c in (1, 2, 3, 4, 6, 8) if c <= a.max_cams]
            if preset == "crowded":
                counts = [c for c in counts if c <= max(4, nreal)]
            for c in counts:
                note = "" if c <= nreal else f"cameras {nreal + 1}-{c} repeat the real streams (load test)"
                r = app_run(ip, names[:c], preset, a.seconds, 2, src_fps, f"{preset}_{c}cam", work)
                runs.append(summarise(r, preset, c, "scaling", 2, note)); print(runs[-1], flush=True)
            r = app_run(ip, names[:1], preset, a.seconds, src_fps, src_fps, f"{preset}_maxrate", work)
            runs.append(summarise(r, preset, 1, "max_rate", src_fps, "app asked to analyse every frame")); print(runs[-1], flush=True)

        imp_preset, imp_c = "lightweight", min(4, a.max_cams)
        def netem(args):
            subprocess.run(["sudo", "tc", "qdisc", "replace", "dev", "lo", "root", "netem"] + args, check=False)
        def clear():
            subprocess.run(["sudo", "tc", "qdisc", "del", "dev", "lo", "root"], check=False)
        for label, args in (("delay200ms_jitter50ms", ["delay", "200ms", "50ms"]), ("loss5pct", ["loss", "5%"])):
            netem(args)
            try:
                r = app_run(ip, names[:imp_c], imp_preset, a.seconds, 2, src_fps, f"imp_{label}", work)
            finally:
                clear()
            runs.append(summarise(r, imp_preset, imp_c, "impairment", 2, f"tc netem {' '.join(args)} on loopback (SIMULATED network condition)"))
            print(runs[-1], flush=True)

        def drop_cam1():
            time.sleep(min(20, a.seconds / 3)); S.stop("cam1")
            time.sleep(min(20, a.seconds / 3)); S.publish("cam1", a.videos[1 % len(a.videos)])
        r = app_run(ip, names[:imp_c], imp_preset, a.seconds, 2, src_fps, "imp_disconnect", work, during=drop_cam1)
        runs.append(summarise(r, imp_preset, imp_c, "impairment", 2, "camera 2 stream stopped for 20 s then restarted (SIMULATED outage)"))
        print(runs[-1], flush=True)
    finally:
        S.close()
    res = {"hardware": hardware_report(), "footage": a.footage, "source_fps": src_fps,
           "source_resolution": [list(s[1:]) for s in src], "target_fps": 2, "seconds_per_run": a.seconds, "runs": runs}
    (out / "rtsp_results.json").write_text(json.dumps(res, indent=1))
    print("saved", out / "rtsp_results.json")


if __name__ == "__main__":
    main()
