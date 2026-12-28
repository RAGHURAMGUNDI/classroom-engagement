"""Live end-to-end harness: the publish-time bar code survives video compression and the delay summary is right."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import live_e2e as L  # noqa: E402


def _noise_frame(h=576, w=720, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_stamp_round_trip_and_blank():
    fr = _noise_frame()
    now = 1_798_000_000_123
    L.stamp(fr, now)
    assert L.read_stamp(fr, now_ms=now + 400) == now
    L.blank_stamp(fr)
    assert L.read_stamp(fr, now_ms=now) is None
    assert (fr[: L.ROWS * L.CELL, : L.BITS * L.CELL] == 127).all()


def test_unreadable_or_too_small_frames_give_none():
    assert L.read_stamp(_noise_frame(seed=3)) is None
    assert L.read_stamp(np.zeros((10, 10, 3), np.uint8)) is None
    assert L.read_stamp(None) is None


def test_stamp_unwraps_32_bit_rollover():
    sent = (1 << 32) * 400 - 50            # just before a wrap
    fr = L.stamp(_noise_frame(), sent)
    assert L.read_stamp(fr, now_ms=sent + 300) == sent   # read just after the wrap


def test_stamp_survives_jpeg_compression():
    cv2 = pytest.importorskip("cv2")
    fr = L.stamp(_noise_frame(seed=1), 1_798_000_000_999)
    ok, buf = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, 30])
    dec = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    assert L.read_stamp(dec, now_ms=1_798_000_001_500) == 1_798_000_000_999


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_stamp_survives_h264_like_the_live_stream(tmp_path):
    cv2 = pytest.importorskip("cv2")
    h, w, n = 288, 400, 10
    sent = [1_798_000_000_000 + 40 * i for i in range(n)]
    raw = b"".join(L.stamp(_noise_frame(h, w, seed=i), s).tobytes() for i, s in enumerate(sent))
    out = tmp_path / "x.mp4"      # temporary, deleted with tmp_path; random noise, no people
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
                    "-framerate", "25", "-i", "-", "-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency",
                    "-pix_fmt", "yuv420p", str(out)], input=raw, check=True)
    cap = cv2.VideoCapture(str(out))
    got = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        got.append(L.read_stamp(fr, now_ms=sent[-1] + 1000))
    cap.release()
    assert got == sent


def test_summary_per_camera_per_minute_and_pass_mark():
    s = [{"t": 1.0, "cam": 0, "delay_s": 0.2}, {"t": 2.0, "cam": 0, "delay_s": 0.4},
         {"t": 61.0, "cam": 0, "delay_s": 0.3}, {"t": 61.5, "cam": 1, "delay_s": 2.5},
         {"t": 62.0, "cam": 1, "delay_s": None}]
    r = L.summarise_delays(s, 2, limit_s=2.0)
    c0, c1 = r["per_camera"]
    assert c0["analysed_frames"] == 3 and c0["delay_s_max"] == 0.4 and c0["delay_s_median"] == 0.3
    assert c1["unreadable_stamps"] == 1 and c1["over_limit_frames"] == 1
    assert [m["minute"] for m in r["per_minute"]] == [0, 1]
    assert r["per_minute"][0]["cam1_n"] == 0 and r["per_minute"][0]["cam1_max_s"] is None
    assert r["overall_max_s"] == 2.5 and r["stayed_under_limit"] is False
    assert L.summarise_delays(s[:3], 2)["stayed_under_limit"] is True
    assert L.summarise_delays([], 2)["stayed_under_limit"] is False   # no data is not a pass
