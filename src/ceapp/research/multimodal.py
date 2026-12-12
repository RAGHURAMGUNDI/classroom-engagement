"""Multimodal teaching-phase inference: vision + optional audio + instructor-marked events.

Per minute m and phase c in {lecture, individual_work, discussion, qa, transition}:

1. Modality models give class probabilities from class-level features only:
     p_V(c | x_V)  vision: head raised %, head lowered %, oriented to front %, movement
     p_A(c | x_A)  audio:  instructor %, class %, overlap %, silence %, turns, rel. activity
   Each is a Gaussian naive-Bayes model. Default parameters are written-down prior
   guesses (DEFAULT_PARAMS); `fit()` re-estimates them from minutes with INDEPENDENT
   annotations (evaluate_multimodal.py does this with leave-one-session-out).
2. Instructor-marked events in the minute give p_E(c) (e.g. "question" -> qa).
3. Reliability weights in [0, 1]:
     w_V = (1 - unknown share) * min(1, measured people / k_ref), 0 if the minute is suppressed
     w_A = clip((SNR_dB - 5) / 15, 0, 1) * (1 - clipping share), 0 if audio unavailable
     w_E = 1 if any event, else 0
4. Log-linear (product-of-experts) fusion:
     log p_F(c) = log pi(c) + w_V log p_V(c) + w_A log p_A(c) + w_E log p_E(c) - log Z
   With audio missing w_A = 0, which is exactly the vision-only model (automatic fallback).
5. Optional temporal smoothing over the lesson: forward-backward on a sticky Markov chain
   (stay probability `stay`), using p_F as emission scores.
6. Disagreement and uncertainty per minute:
     D = Jensen-Shannon divergence(p_V, p_A) in bits (0 = agree, 1 = completely disagree),
         flagged when D > 0.5 and both w_V, w_A > 0.5;
     H = entropy(p_F) / log2(5)  (0 = certain, 1 = uniform).
Every output is an INFERENCE about teaching activity from aggregate signals, never a
statement about any student.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

PHASES = ("lecture", "individual_work", "discussion", "qa", "transition")
VISUAL = ("head_up_pct", "looking_down_pct", "facing_front_pct", "movement")
AUDIO = ("audio_instructor_pct", "audio_class_pct", "audio_overlap_pct", "audio_silence_pct", "audio_turns",
         "audio_rel_activity_db")

# Prior guesses (mean, sd) per phase and feature. To be replaced by fit() on annotated data.
DEFAULT_PARAMS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "lecture":         {"head_up_pct": (75, 12), "looking_down_pct": (25, 12), "facing_front_pct": (70, 15),
                        "movement": (0.05, 0.04), "audio_instructor_pct": (75, 15), "audio_class_pct": (5, 6),
                        "audio_overlap_pct": (2, 3), "audio_silence_pct": (22, 12), "audio_turns": (1, 1.5),
                        "audio_rel_activity_db": (8, 5)},
    "individual_work": {"head_up_pct": (30, 15), "looking_down_pct": (70, 15), "facing_front_pct": (45, 20),
                        "movement": (0.05, 0.04), "audio_instructor_pct": (8, 8), "audio_class_pct": (12, 10),
                        "audio_overlap_pct": (1, 2), "audio_silence_pct": (80, 12), "audio_turns": (1, 1.5),
                        "audio_rel_activity_db": (3, 3)},
    "discussion":      {"head_up_pct": (45, 15), "looking_down_pct": (55, 15), "facing_front_pct": (30, 15),
                        "movement": (0.10, 0.06), "audio_instructor_pct": (8, 8), "audio_class_pct": (85, 12),
                        "audio_overlap_pct": (5, 5), "audio_silence_pct": (10, 10), "audio_turns": (2, 2),
                        "audio_rel_activity_db": (15, 6)},
    "qa":              {"head_up_pct": (80, 12), "looking_down_pct": (20, 12), "facing_front_pct": (65, 15),
                        "movement": (0.06, 0.04), "audio_instructor_pct": (45, 15), "audio_class_pct": (35, 15),
                        "audio_overlap_pct": (5, 5), "audio_silence_pct": (25, 12), "audio_turns": (8, 4),
                        "audio_rel_activity_db": (10, 5)},
    "transition":      {"head_up_pct": (50, 25), "looking_down_pct": (50, 25), "facing_front_pct": (50, 25),
                        "movement": (0.08, 0.06), "audio_instructor_pct": (40, 25), "audio_class_pct": (40, 25),
                        "audio_overlap_pct": (5, 6), "audio_silence_pct": (35, 25), "audio_turns": (4, 4),
                        "audio_rel_activity_db": (9, 7)},
}
# Instructor-marked event -> phase evidence (probability mass on the phase it signals)
EVENT_EVIDENCE = {"question": "qa", "poll": "qa", "group_task": "discussion", "pair_discussion": "discussion",
                  "worksheet": "individual_work", "problem_solving": "individual_work",
                  "slide_change": "lecture", "board_writing": "lecture", "break": "transition"}
EVENT_MASS = 0.6


class GaussianPhaseModel:
    def __init__(self, features: Sequence[str], params: Optional[Dict] = None, var_floor: float = 1e-3):
        self.features = list(features)
        self.params = {c: {f: (params or DEFAULT_PARAMS)[c][f] for f in self.features} for c in PHASES}
        self.prior = {c: 1.0 / len(PHASES) for c in PHASES}
        self.var_floor = var_floor
        self.fitted = False

    def fit(self, rows: List[Dict], labels: List[str], shrink: float = 2.0) -> "GaussianPhaseModel":
        """Re-estimate means/SDs per phase from annotated minutes. Phases with few minutes are
        shrunk towards the prior guesses (pseudo-count `shrink`)."""
        for c in PHASES:
            sel = [r for r, y in zip(rows, labels) if y == c]
            for f in self.features:
                v = np.array([r.get(f) for r in sel if r.get(f) is not None], float)
                m0, s0 = DEFAULT_PARAMS[c][f]
                n = len(v)
                m = (v.sum() + shrink * m0) / (n + shrink) if n else m0
                var = ((((v - m) ** 2).sum() + shrink * s0 ** 2) / (n + shrink)) if n else s0 ** 2
                self.params[c][f] = (float(m), float(math.sqrt(max(var, self.var_floor))))
            self.prior[c] = (len(sel) + 1.0) / (len(rows) + len(PHASES))
        self.fitted = True
        return self

    def log_lik(self, row: Dict) -> Optional[np.ndarray]:
        used = [f for f in self.features if row.get(f) is not None and np.isfinite(row.get(f))]
        if not used:
            return None
        ll = np.zeros(len(PHASES))
        for i, c in enumerate(PHASES):
            for f in used:
                m, s = self.params[c][f]
                ll[i] += -0.5 * ((row[f] - m) / s) ** 2 - math.log(s)
        return ll

    def proba(self, row: Dict) -> Optional[np.ndarray]:
        ll = self.log_lik(row)
        if ll is None:
            return None
        return _softmax(ll)


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / e.sum()


def event_proba(events: Sequence[str]) -> Optional[np.ndarray]:
    hits = [EVENT_EVIDENCE[e] for e in events if e in EVENT_EVIDENCE]
    if not hits:
        return None
    p = np.zeros(len(PHASES)) + 1e-9
    for h in hits:
        q = np.full(len(PHASES), (1 - EVENT_MASS) / (len(PHASES) - 1))
        q[PHASES.index(h)] = EVENT_MASS
        p = p + q
    return p / p.sum()


def visual_weight(row: Dict, k_ref: int = 15) -> float:
    if row.get("insufficient") or row.get("head_up_pct") is None:
        return 0.0
    unk = (row.get("unknown_pct") or 0) / 100.0
    n = row.get("behaviour_people") or row.get("people_mean") or 0
    return float(np.clip((1 - unk) * min(1.0, n / k_ref), 0, 1))


def audio_weight(row: Dict) -> float:
    if not row.get("audio_available"):
        return 0.0
    snr = row.get("audio_snr_db")
    q = 0.6 if snr is None else float(np.clip((snr - 5) / 15, 0, 1))
    return q * (1 - (row.get("audio_clipping_pct") or 0) / 100.0)


def jsd_bits(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)
    kl = lambda a, b: float(np.sum(np.where(a > 0, a * np.log2(np.maximum(a, 1e-12) / np.maximum(b, 1e-12)), 0)))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


class MultimodalPhaseFusion:
    def __init__(self, visual: Optional[GaussianPhaseModel] = None, audio: Optional[GaussianPhaseModel] = None,
                 use: str = "VAE", stay: float = 0.85):
        self.v = visual or GaussianPhaseModel(VISUAL)
        self.a = audio or GaussianPhaseModel(AUDIO)
        self.use = use           # which modalities may be used: any of "V", "A", "E"
        self.stay = stay

    def minute(self, row: Dict, events: Sequence[str] = ()) -> Dict:
        pv = self.v.proba(row) if "V" in self.use else None
        pa = self.a.proba(row) if "A" in self.use else None
        pe = event_proba(events) if "E" in self.use else None
        wv = visual_weight(row) if pv is not None else 0.0
        wa = audio_weight(row) if pa is not None else 0.0
        we = 1.0 if pe is not None else 0.0
        prior = np.array([self.v.prior[c] for c in PHASES])
        logp = np.log(prior)
        for p, w in ((pv, wv), (pa, wa), (pe, we)):
            if p is not None and w > 0:
                logp = logp + w * np.log(np.maximum(p, 1e-9))
        pf = _softmax(logp)
        used = "".join(m for m, w in (("V", wv), ("A", wa), ("E", we)) if w > 0) or "-"
        d = jsd_bits(pv, pa) if pv is not None and pa is not None else None
        return {"probs": pf, "p_visual": pv, "p_audio": pa, "w_visual": wv, "w_audio": wa, "modalities": used,
                "disagreement": d, "conflict": bool(d is not None and d > 0.5 and wv > 0.5 and wa > 0.5),
                "entropy": float(-np.sum(pf * np.log2(np.maximum(pf, 1e-12))) / math.log2(len(PHASES)))}

    def smooth(self, prob_seq: List[np.ndarray]) -> List[np.ndarray]:
        """Forward-backward smoothing of per-minute posteriors on a sticky Markov chain."""
        K = len(PHASES)
        T = np.full((K, K), (1 - self.stay) / (K - 1))
        np.fill_diagonal(T, self.stay)
        n = len(prob_seq)
        if n == 0:
            return []
        alpha = np.zeros((n, K))
        a = np.full(K, 1.0 / K) * prob_seq[0]
        alpha[0] = a / a.sum()
        for t in range(1, n):
            a = (alpha[t - 1] @ T) * prob_seq[t]
            alpha[t] = a / a.sum()
        beta = np.ones(K)
        out = [None] * n
        for t in range(n - 1, -1, -1):
            g = alpha[t] * beta
            out[t] = g / g.sum()
            beta = T @ (prob_seq[t] * beta)
            beta = beta / beta.sum()
        return out

    def session(self, rows: List[Dict], events_by_minute: Optional[Dict[int, List[str]]] = None,
                smooth: bool = True) -> List[Dict]:
        events_by_minute = events_by_minute or {}
        res = [self.minute(r, events_by_minute.get(r.get("minute"), [])) for r in rows]
        if smooth and res:
            sm = self.smooth([r["probs"] for r in res])
            for r, p in zip(res, sm):
                r["probs"] = p
                r["entropy"] = float(-np.sum(p * np.log2(np.maximum(p, 1e-12))) / math.log2(len(PHASES)))
        for r in res:
            r["phase"] = PHASES[int(np.argmax(r["probs"]))]
            r["confidence"] = float(np.max(r["probs"]))
        return res


def save_models(path, fusion: "MultimodalPhaseFusion") -> None:
    """Write fitted parameters (class-level means/SDs per phase, no data) to JSON."""
    import json
    json.dump({"visual": fusion.v.params, "audio": fusion.a.params, "prior": fusion.v.prior,
               "note": "fitted from annotated minutes; class-level summary statistics only"},
              open(path, "w"), indent=1)


def load_models(path, stay: float = 0.85) -> "MultimodalPhaseFusion":
    import json
    d = json.load(open(path))
    v = GaussianPhaseModel(VISUAL)
    a = GaussianPhaseModel(AUDIO)
    for c in PHASES:
        v.params[c] = {f: tuple(d["visual"][c][f]) for f in VISUAL}
        a.params[c] = {f: tuple(d["audio"][c][f]) for f in AUDIO}
    v.prior = dict(d.get("prior", v.prior))
    v.fitted = a.fitted = True
    return MultimodalPhaseFusion(v, a, stay=stay)
