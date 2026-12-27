"""Estimate the audio -> video clock mapping (offset and drift) for config `audio.sync`.

Recommended: a clap (or clapperboard) at the START and the END of the session, visible on
camera and audible on the microphones.

    python estimate_av_sync.py --wav lesson.wav --channel 1 --video-claps 4.20 2702.85
    python estimate_av_sync.py --simulate --offset 1.3 --drift-ppm 120     # check on simulated audio

The audio claps are found automatically (sudden level jumps); the video clap times are
read from the video by a person (frame numbers / fps). Nothing is saved except the two
numbers printed for config.yaml.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp.audio.io import wav_blocks  # noqa: E402
from ceapp.audio.sync import clap_onsets, from_events  # noqa: E402
from ceapp.audio.vad import FRAME, FRAME_S, SR, level_dbfs  # noqa: E402


def levels_from_wav(path, channel):
    out = []
    for _, ch in wav_blocks(Path(path), {"x": channel}):
        x = ch["x"]
        out += [level_dbfs(x[i * FRAME:(i + 1) * FRAME]) for i in range(len(x) // FRAME)]
    return out


def simulated(offset, drift_ppm, minutes=45, seed=0):
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 / FRAME_S)
    lv = -50 + rng.normal(0, 2, n) + 15 * (rng.random(n) < 0.3)      # speech-like level changes
    b = 1 + drift_ppm * 1e-6
    true_video = [5.0, minutes * 60 - 10.0]
    audio_times = [(tv - offset) / b for tv in true_video]
    for ta in audio_times:
        i = int(ta / FRAME_S)
        lv[i:i + 3] = -5.0                                            # clap
    return list(lv), true_video


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav")
    ap.add_argument("--channel", type=int, default=0)
    ap.add_argument("--video-claps", nargs="*", type=float, default=[])
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--offset", type=float, default=1.3)
    ap.add_argument("--drift-ppm", type=float, default=120.0)
    a = ap.parse_args()
    if a.simulate:
        lv, vclaps = simulated(a.offset, a.drift_ppm)
        print(f"SIMULATED: true offset {a.offset:+.3f} s, true drift {a.drift_ppm:+.1f} ppm")
    else:
        if not a.wav or not a.video_claps:
            sys.exit("Give --wav and the clap times seen in the video (--video-claps), or --simulate")
        lv, vclaps = levels_from_wav(a.wav, a.channel), a.video_claps
    aclaps = clap_onsets(lv, FRAME_S)
    if len(aclaps) < len(vclaps):
        sys.exit(f"Found {len(aclaps)} clap(s) in the audio but {len(vclaps)} in the video; check the recording.")
    # match in order: the k-th video clap to the audio clap closest in rank order
    pick = [aclaps[0]] if len(vclaps) == 1 else [aclaps[0], aclaps[-1]]
    clock = from_events(pick, vclaps[:len(pick)])
    print(f"audio claps at {[round(x, 3) for x in pick]} s; video claps at {vclaps}")
    print(f"audio:\n  sync:\n    offset_s: {clock.a:.3f}\n    drift_ppm: {clock.drift_ppm:.1f}")


if __name__ == "__main__":
    main()
