"""Local voice activity detection (VAD). Speech/no-speech only.

No transcription, no speaker or voice identification, no emotion recognition. The
samples given to a detector are processed in memory and dropped; only per-frame
speech probabilities and sound levels leave this module.

Three interchangeable detectors, all producing one result per 32 ms frame
(512 samples at 16 kHz):

- EnergyVAD  : always available. Band energy (300-3400 Hz) against an adaptive noise
               floor plus a spectral-flatness gate. Transparent but easily fooled by
               loud non-speech sounds (chairs, fans).
- WebRTCVAD  : Google's WebRTC GMM detector (package `webrtcvad-wheels`, MIT). Three
               10 ms sub-frames per 32 ms frame; probability = share voiced.
- SileroVAD  : Silero VAD v5+ ONNX model (MIT), run with ONNX Runtime. The model file is
               extracted from the `silero-vad` wheel by `download_models.py --vad`.

Frame result: (speech_prob 0..1, level_dbfs). level_dbfs is the RMS level of the frame
in dB relative to full scale (0 dBFS = loudest possible), for relative activity.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

SR = 16000
FRAME = 512                 # 32 ms at 16 kHz
FRAME_S = FRAME / SR
Result = Tuple[float, float]


def level_dbfs(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20.0 * np.log10(max(rms, 1e-6))


class EnergyVAD:
    """Band energy above an adaptive noise floor, gated by spectral flatness.

    p = sigmoid((band_db - (floor_db + margin_db)) / slope_db), multiplied by a
    flatness gate (white-ish noise has flatness near 1, voiced speech far below).
    The floor is the 10th percentile of band_db over the last `floor_window_s`.
    A decision of "speech" is held for `hangover_frames` (~200 ms) to bridge the dips
    between syllables.
    """

    name = "energy"

    def __init__(self, margin_db: float = 6.0, slope_db: float = 2.0, floor_window_s: float = 20.0,
                 flatness_max: float = 0.55, hangover_frames: int = 6):
        self.margin, self.slope, self.flat_max = margin_db, slope_db, flatness_max
        self.hangover, self._hold = hangover_frames, 0
        self.hist = deque(maxlen=int(floor_window_s / FRAME_S))
        freqs = np.fft.rfftfreq(FRAME, 1 / SR)
        self.band = (freqs >= 300) & (freqs <= 3400)
        self.win = np.hanning(FRAME)

    def frame(self, x: np.ndarray) -> Result:
        lvl = level_dbfs(x)
        spec = np.abs(np.fft.rfft(x * self.win)) ** 2 + 1e-12
        band_db = 10 * np.log10(spec[self.band].sum() / FRAME)
        self.hist.append(band_db)
        floor = float(np.percentile(self.hist, 10)) if len(self.hist) >= 10 else band_db - self.margin
        sb = spec[self.band]
        flatness = float(np.exp(np.mean(np.log(sb))) / np.mean(sb))
        p = 1.0 / (1.0 + np.exp(-(band_db - floor - self.margin) / self.slope))
        if flatness > self.flat_max:
            p *= max(0.0, 1.0 - (flatness - self.flat_max) / (1 - self.flat_max))
        # hangover: speech has short dips between syllables; hold the decision ~200 ms
        if p >= 0.5:
            self._hold = self.hangover
        elif self._hold > 0:
            self._hold -= 1
            p = max(p, 0.5)
        return float(np.clip(p, 0, 1)), lvl


class WebRTCVAD:
    name = "webrtc"

    def __init__(self, aggressiveness: int = 2):
        import webrtcvad  # package: webrtcvad-wheels (MIT)
        self.vad = webrtcvad.Vad(int(aggressiveness))

    def frame(self, x: np.ndarray) -> Result:
        pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16)
        votes = [self.vad.is_speech(pcm[i:i + 160].tobytes(), SR) for i in (0, 160, 320)]
        return float(np.mean(votes)), level_dbfs(x)


class SileroVAD:
    """Silero VAD ONNX model, used exactly as Silero's own OnnxWrapper does (64-sample
    context + 512-sample chunk, recurrent state of shape (2, 1, 128))."""

    name = "silero"

    def __init__(self, model_path: Path):
        import onnxruntime as ort
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Silero VAD model not found at {model_path}. "
                                    "Run once (needs internet): python download_models.py --vad")
        opts = ort.SessionOptions()
        opts.inter_op_num_threads = opts.intra_op_num_threads = 1
        self.sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, 64), np.float32)
        self.sr = np.array(SR, dtype=np.int64)

    def frame(self, x: np.ndarray) -> Result:
        chunk = np.asarray(x, np.float32).reshape(1, -1)
        inp = np.concatenate([self.context, chunk], axis=1)
        out, self.state = self.sess.run(None, {"input": inp, "state": self.state, "sr": self.sr})
        self.context = inp[:, -64:]
        return float(out[0, 0]), level_dbfs(x)


def make_vad(kind: str, models_dir: Optional[Path] = None, **kw):
    if kind == "energy":
        return EnergyVAD(**kw)
    if kind == "webrtc":
        return WebRTCVAD(**kw)
    if kind == "silero":
        return SileroVAD(Path(models_dir or "models") / "vad" / "silero_vad.onnx")
    raise ValueError(f"Unknown VAD '{kind}'")


def run_vad(vad, samples: np.ndarray) -> List[Result]:
    """Run a detector over a mono 16 kHz signal; returns one result per 32 ms frame."""
    n = len(samples) // FRAME
    return [vad.frame(samples[i * FRAME:(i + 1) * FRAME]) for i in range(n)]
