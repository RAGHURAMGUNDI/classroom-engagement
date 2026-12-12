"""Turns an approved audio source into per-frame speech activity on the VIDEO clock.

Sources: an approved WAV recording, a live interface (optional sounddevice), or the
simulator. Each block of samples goes through the VAD and is dropped at once. If the
source fails (unplugged, unreadable), the feed marks itself unavailable and the session
continues vision-only.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from .sync import AVClock
from .vad import FRAME, FRAME_S, make_vad

Frame = Tuple[float, Optional[tuple], Optional[tuple]]


class AudioFeed:
    def __init__(self, blocks, channels: Dict[str, int], vad_kind: str, clock: AVClock,
                 models_dir: Optional[Path] = None):
        self.blocks = blocks
        self.clock = clock
        self.vads = {name: make_vad(vad_kind, models_dir) for name in channels}
        self.buf: deque = deque()
        self.available = True
        self.error: Optional[str] = None
        self.done = False

    def _fill_one(self) -> bool:
        try:
            t0, chans = next(self.blocks)
        except StopIteration:
            self.done = True
            return False
        except Exception as e:  # device unplugged, unreadable file, ...
            self.available, self.error, self.done = False, f"{type(e).__name__}: {e}", True
            return False
        n = min(len(x) for x in chans.values()) // FRAME
        for i in range(n):
            res = {name: self.vads[name].frame(x[i * FRAME:(i + 1) * FRAME]) for name, x in chans.items()}
            tv = self.clock.to_video(t0 + i * FRAME_S)
            self.buf.append((tv, res.get("instructor"), res.get("classroom")))
        del chans
        return True

    def pull_until(self, t_video: float) -> List[Frame]:
        out = []
        while True:
            while self.buf and self.buf[0][0] < t_video:
                out.append(self.buf.popleft())
            if self.buf or self.done:
                return out
            if not self._fill_one():
                return out


class SimAudioFeed:
    """Simulated audio frames (see simaudio.SimAudio), already on the video clock with the
    simulated clock error; `clock` (the app's estimate) is applied on top as correction."""

    def __init__(self, simaudio, clock: AVClock, block_s: float = 1.0):
        self.sa, self.clock, self.block_s = simaudio, clock, block_s
        self.t_audio = 0.0
        self.buf: deque = deque()
        self.available, self.error, self.done = True, None, False

    def pull_until(self, t_video: float) -> List[Frame]:
        out = []
        while True:
            while self.buf and self.buf[0][0] < t_video:
                out.append(self.buf.popleft())
            if self.buf:
                return out
            frames = self.sa.frames(self.t_audio, self.t_audio + self.block_s)
            for i, (tv_true, inst, room) in enumerate(frames):
                ta = self.t_audio + i * FRAME_S
                # The app only knows its own clock estimate; the true mapping is inside SimAudio.
                self.buf.append((self.clock.to_video(ta), inst, room))
            self.t_audio += self.block_s
            if not frames:
                return out


def open_audio(cfg: Dict, sim_audio=None, models_dir: Optional[Path] = None):
    """Return an audio feed, or None if audio is disabled / not approved."""
    a = cfg.get("audio") or {}
    if not (a.get("enabled") and a.get("approved")):
        return None
    sy = a.get("sync") or {}
    clock = AVClock(sy.get("offset_s", 0.0), 1.0 + sy.get("drift_ppm", 0.0) * 1e-6)
    chans = dict(a.get("channels") or {})
    # The instructor channel records one identifiable person: it is processed only with
    # the instructor's consent (teacher.consent), like every other teacher measure (R6).
    if not (cfg.get("teacher") or {}).get("consent", False):
        chans.pop("instructor", None)
    if not chans:
        return None
    if sim_audio is not None:
        sim_audio.channels = tuple(chans)
        return SimAudioFeed(sim_audio, clock)
    src = a.get("source")
    if isinstance(src, str) and src.lower().endswith(".wav"):
        from ..config import project_path
        from .io import wav_blocks
        blocks = wav_blocks(project_path(src), chans)
    elif isinstance(src, str) and src.startswith("device:"):
        from .io import live_blocks
        blocks = live_blocks(src.split(":", 1)[1] or None, chans, a.get("device_rate", 48000))
    else:
        raise ValueError("audio.source must be an approved .wav file or 'device:<name or index>'")
    return AudioFeed(iter(blocks), chans, a.get("vad", "energy"), clock, models_dir)
