"""Run the UNCHANGED app pipeline (ceapp.pipeline.run) on live RTSP streams for a fixed time and
report what it achieved. Only the frame source is wrapped, to count frames read (to measure how far
behind live the app falls); inference, fusion, aggregation and storage are the app's own code.

    python benchmarks/rtsp_app_run.py --config run_cfg.json --out run.json
"""
import argparse
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp")

from common import ResourceSampler  # noqa: E402
from ceapp import pipeline  # noqa: E402
from ceapp.config import load_config  # noqa: E402

COUNT = {"frames": 0, "first": None, "last": None, "none": [], "frozen": [], "frozen_max_run": [], "_prev": [], "_run": []}


def wrap_open_sources(orig):
    def opener(*a, **k):
        it, kind = orig(*a, **k)

        class Counting:
            state = it.state

            def __iter__(self):
                for item in it:
                    t, frames = item
                    if not COUNT["none"]:
                        n = len(frames)
                        COUNT.update(none=[0] * n, frozen=[0] * n, frozen_max_run=[0] * n, _prev=[None] * n, _run=[0] * n)
                    for i, fr in enumerate(frames):        # per camera: missing frames, repeated (frozen) frames
                        if fr is None:
                            COUNT["none"][i] += 1
                            COUNT["_prev"][i] = None
                            continue
                        h = hash(fr[::16, ::16].tobytes())
                        if h == COUNT["_prev"][i]:
                            COUNT["frozen"][i] += 1
                            COUNT["_run"][i] += 1
                            COUNT["frozen_max_run"][i] = max(COUNT["frozen_max_run"][i], COUNT["_run"][i])
                        else:
                            COUNT["_run"][i] = 0
                        COUNT["_prev"][i] = h
                    now = time.time()
                    COUNT["first"] = COUNT["first"] or now
                    COUNT["last"] = now
                    COUNT["frames"] += 1
                    yield item
        return Counting(), kind
    return opener


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--source-fps", type=float, default=25.0)
    a = ap.parse_args()
    over = json.loads(Path(a.config).read_text())
    cfg = load_config(overrides=over)
    pipeline.open_sources = wrap_open_sources(pipeline.open_sources)
    t0 = time.time()
    err = None
    with ResourceSampler(0.5) as rs:
        try:
            sid = pipeline.run(cfg, quiet=True)
        except Exception as e:  # report, do not hide
            err, sid = f"{type(e).__name__}: {e}", None
    wall = time.time() - t0
    rows = []
    if sid is not None:
        con = sqlite3.connect(cfg["storage"]["database"])
        con.row_factory = sqlite3.Row
        rows = [dict(r) for r in con.execute("SELECT * FROM minutes WHERE session_id=?", (sid,))]
    span = (COUNT["last"] - COUNT["first"]) if COUNT["first"] else 0.0
    keys = ("fps", "latency_ms_mean", "latency_ms_p95", "cpu_pct", "mem_mb", "people_mean", "camera_dropout_s",
            "multi_view_pct", "sample_fps_avg")
    res = {"error": err, "wall_s": round(wall, 1), "frames_read": COUNT["frames"], "read_span_s": round(span, 1),
           # each loop step reads one frame from every camera; a live source delivers source_fps of them
           "read_rate_fps": round(COUNT["frames"] / span, 2) if span else None,
           "lag_end_s": round(span - COUNT["frames"] / a.source_fps, 1) if span else None,
           "frames_missing_per_camera": COUNT["none"], "frames_repeated_per_camera": COUNT["frozen"],
           "longest_repeat_run_per_camera": COUNT["frozen_max_run"],
           "minutes": [{k: r.get(k) for k in keys} for r in rows], "resources": rs.summary()}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "minutes"}, indent=1))


if __name__ == "__main__":
    main()
