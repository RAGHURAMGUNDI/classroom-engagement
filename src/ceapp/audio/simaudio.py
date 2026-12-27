"""SIMULATED classroom audio, for tests, validation and demos only (never real data).

Speech activity follows the simulated lesson (SimClassroom schedule and events):

  phase            instructor speaking          class (room) speaking
  lecture          long talk spurts (~85 %)     rare, short
  qa               alternating with the class   answers after questions, some overlap
  discussion       occasional                   continuous babble
  individual_work  occasional short remarks     low murmur
  transition       mixed                        mixed

Two output levels:
- feature level (fast, used for whole lessons): per 32 ms frame and channel a VAD
  probability and a level in dBFS, with detector errors that grow as SNR falls;
- waveform level (used to test the real detectors on short clips): speech-like
  band-limited noise with syllable-rate amplitude modulation over a noise floor.

Clock model: the audio device clock runs at rate b relative to video time with
offset a (t_video = a + b * t_audio), and dropouts remove whole stretches of audio.
The phase-dependent speech patterns are the simulator's assumptions, and the
multimodal phase model learns them back: results on this simulator are mechanics
checks, not evidence about real classrooms.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from .vad import FRAME, FRAME_S, SR

# (mean ON duration s, mean OFF duration s) per phase and party
SPURTS = {
    "lecture":         {"inst": (6.0, 0.8), "class": (1.2, 60.0)},
    "qa":              {"inst": (4.0, 4.0), "class": (3.0, 5.0)},
    "discussion":      {"inst": (2.0, 25.0), "class": (20.0, 1.0)},
    "individual_work": {"inst": (2.0, 30.0), "class": (1.5, 12.0)},
    "transition":      {"inst": (3.0, 4.0), "class": (3.0, 4.0)},
}
LEVEL = {"inst_lapel": -24.0, "class_room": -33.0, "babble_room": -29.0}


class SimAudio:
    def __init__(self, sim, seed: int = 0, snr_db: float = 25.0, leak_atten_db: float = 20.0,
                 offset_s: float = 0.0, drift_ppm: float = 0.0, dropout_rate: float = 0.0,
                 channels=("instructor", "classroom")):
        self.sim, self.rng = sim, np.random.default_rng(seed)
        self.snr, self.atten = snr_db, leak_atten_db
        self.a, self.b = offset_s, 1.0 + drift_ppm * 1e-6
        self.dropout_rate = dropout_rate
        self.channels = channels
        self.state = {"inst": False, "class": False}
        self.until = {"inst": 0.0, "class": 0.0}
        self.drop_until = -1.0
        self.truth: List[Tuple[float, bool, bool]] = []   # (video time, inst speaking, class speaking)

    # ---------------------------------------------------------------- truth
    def _step(self, tv: float):
        phase = self.sim.phase_at(tv)
        if phase != getattr(self, "_phase", None):      # a new activity restarts both spurt processes
            self._phase = phase
            self.until = {"inst": tv, "class": tv}
        recent_slide = any(0 <= tv - e < 8 for e, k in self.sim.events if k == "slide_change")
        for party in ("inst", "class"):
            if tv >= self.until[party]:
                on_m, off_m = SPURTS[phase][party]
                if party == "inst" and recent_slide:
                    on_m, off_m = 8.0, 0.5
                if phase == "qa" and party == "class" and self.state["inst"]:
                    self.state[party] = False                    # class waits for the question
                    self.until[party] = tv + self.rng.exponential(1.0)
                    continue
                self.state[party] = not self.state[party]
                m = on_m if self.state[party] else off_m
                self.until[party] = tv + max(0.2, self.rng.exponential(m))
        return self.state["inst"], self.state["class"]

    # --------------------------------------------------------- feature level
    def _p(self, speaking: bool, snr: float) -> float:
        # detector error falls with SNR: ~2 % at 30 dB, ~25 % at 5 dB
        err = float(np.clip(0.35 * np.exp(-snr / 10.0), 0.01, 0.45))
        if self.rng.random() < err:
            speaking = not speaking
        return float(np.clip(self.rng.beta(8, 2) if speaking else self.rng.beta(2, 8), 0, 1))

    def frames(self, t_audio0: float, t_audio1: float) -> List[Tuple[float, Optional[tuple], Optional[tuple]]]:
        """Simulated per-frame (video_time, instructor (p, L) or None, room (p, L) or None)."""
        out = []
        n = int((t_audio1 - t_audio0) / FRAME_S)
        noise = -25.0 - self.snr - 5.0                      # room noise floor, dBFS
        for i in range(n):
            ta = t_audio0 + i * FRAME_S
            tv = self.a + self.b * ta
            if self.dropout_rate and tv >= self.drop_until and self.rng.random() < self.dropout_rate * FRAME_S / 30:
                self.drop_until = tv + self.rng.uniform(5, 60)
            if tv < self.drop_until:
                out.append((tv, None, None))
                continue
            si, sc = self._step(tv)
            self.truth.append((tv, si, sc))
            phase = self.sim.phase_at(tv)
            inst = room = None
            if "instructor" in self.channels:
                L = LEVEL["inst_lapel"] + self.rng.normal(0, 2) if si else noise + 10 + self.rng.normal(0, 2)
                inst = (self._p(si, self.snr + 10), L)
            if "classroom" in self.channels:
                parts = [10 ** ((noise + self.rng.normal(0, 1.5)) / 10)]
                if si:
                    parts.append(10 ** ((LEVEL["inst_lapel"] - self.atten + self.rng.normal(0, 2)) / 10))
                if sc:
                    base = LEVEL["babble_room"] if phase == "discussion" else LEVEL["class_room"]
                    parts.append(10 ** ((base + self.rng.normal(0, 3)) / 10))
                L = 10 * np.log10(sum(parts))
                room = (self._p(si or sc, self.snr), float(L))
            out.append((tv, inst, room))
        return out

    # -------------------------------------------------------- waveform level
    def waveform(self, speaking: List[bool], level_db: float = -30.0, noise_db: float = -60.0) -> np.ndarray:
        """Speech-like waveform for a sequence of 32 ms frames (True = speech)."""
        return synth(speaking, self.rng, level_db, noise_db)


def synth(speaking: List[bool], rng, level_db: float = -30.0, noise_db: float = -60.0) -> np.ndarray:
    """Speech-like signal: a harmonic voiced source (f0 100-220 Hz) shaped by two
    formant-like resonances, with 4 Hz syllable modulation, over white noise."""
    n = len(speaking) * FRAME
    t = np.arange(n) / SR
    f0 = 140 + 40 * np.sin(2 * np.pi * 0.3 * t + rng.uniform(0, 6))
    phase = 2 * np.pi * np.cumsum(f0) / SR
    voiced = sum((1.0 / h) * np.sin(h * phase) for h in range(1, 25))
    spec = np.fft.rfft(voiced)
    f = np.fft.rfftfreq(n, 1 / SR)
    env = np.exp(-((f - 600) / 250) ** 2) + 0.6 * np.exp(-((f - 1700) / 400) ** 2) + 0.05
    voiced = np.fft.irfft(spec * env, n)
    syll = 0.5 * (1 + np.sin(2 * np.pi * 4.0 * t + rng.uniform(0, 6))) ** 2
    mask = np.repeat(np.asarray(speaking, float), FRAME)
    sig = voiced * syll * mask
    sig *= 10 ** (level_db / 20) / (np.sqrt(np.mean(sig[mask > 0] ** 2)) + 1e-12) if mask.any() else 0
    noise = rng.normal(0, 10 ** (noise_db / 20), n)
    return (sig + noise).astype(np.float32)
