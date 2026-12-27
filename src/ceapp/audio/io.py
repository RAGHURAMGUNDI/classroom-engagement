"""Audio input for approved microphone channels. Samples are read in short blocks,
converted to 16 kHz mono per channel, handed to a VAD and dropped. Nothing is written.

Sources:
- WAV files (approved recordings), via the standard-library `wave` module;
- a live audio interface via the optional `sounddevice` package (not installed by
  default; audio is off until institutional approval).

Channel map (config `audio.channels`): {"instructor": 0, "classroom": 1} means
channel 0 of the device/file is the instructor's lapel microphone and channel 1 a room
microphone. Each is a separately approved channel; there is no speaker identification.
"""

from __future__ import annotations

import wave
from pathlib import Path
from typing import Dict, Iterator, Tuple

import numpy as np

from .vad import SR


def resample(x: np.ndarray, sr_in: int, sr_out: int = SR) -> np.ndarray:
    """Resample by an anti-aliased integer decimation when possible, else linear
    interpolation after a moving-average low-pass. Adequate for voice activity (not for
    listening)."""
    if sr_in == sr_out:
        return x.astype(np.float32)
    if sr_in % sr_out == 0:
        q = sr_in // sr_out
        k = np.ones(q) / q
        y = np.convolve(x, k, mode="same")[::q]
        return y.astype(np.float32)
    if sr_in > sr_out:
        w = max(1, int(round(sr_in / sr_out)))
        x = np.convolve(x, np.ones(w) / w, mode="same")
    t_out = np.arange(int(len(x) * sr_out / sr_in)) / sr_out
    return np.interp(t_out, np.arange(len(x)) / sr_in, x).astype(np.float32)


def wav_blocks(path: Path, channels: Dict[str, int], block_s: float = 1.0
               ) -> Iterator[Tuple[float, Dict[str, np.ndarray]]]:
    """Yield (start_time_s, {channel_name: 16 kHz float32 samples}) blocks from a WAV file."""
    with wave.open(str(path), "rb") as w:
        n_ch, sw, sr = w.getnchannels(), w.getsampwidth(), w.getframerate()
        if sw != 2:
            raise ValueError("Only 16-bit PCM WAV is supported")
        for name, idx in channels.items():
            if idx >= n_ch:
                raise ValueError(f"audio channel '{name}' = {idx}, but the file has {n_ch} channel(s)")
        per = int(sr * block_s)
        t = 0.0
        while True:
            raw = w.readframes(per)
            if not raw:
                break
            a = np.frombuffer(raw, dtype=np.int16).reshape(-1, n_ch).astype(np.float32) / 32768.0
            yield t, {name: resample(a[:, idx], sr) for name, idx in channels.items()}
            t += len(a) / sr
            del a, raw


def live_blocks(device, channels: Dict[str, int], sr_in: int = 48000, block_s: float = 1.0
                ) -> Iterator[Tuple[float, Dict[str, np.ndarray]]]:  # pragma: no cover - needs hardware
    """Yield blocks from a live audio interface (optional `sounddevice`)."""
    import time

    import sounddevice as sd
    n_ch = max(channels.values()) + 1
    t0 = time.time()
    with sd.InputStream(device=device, channels=n_ch, samplerate=sr_in, dtype="float32") as stream:
        while True:
            a, _ = stream.read(int(sr_in * block_s))
            yield time.time() - t0 - block_s, {name: resample(a[:, idx], sr_in) for name, idx in channels.items()}
            del a
