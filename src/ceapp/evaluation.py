"""Evaluation statistics for validating the system against human observers.

Used by evaluate_phases.py (issue 5) and the real-video validation protocol
(docs/validation_protocol.md, issue 10). Pure NumPy, no model or data inside.

Categorical agreement : confusion matrix, accuracy, per-class precision/recall/F1,
                        macro-F1, Cohen's kappa, Krippendorff's alpha (nominal)
Continuous agreement  : MAE, bias, Bland-Altman limits, ICC(2,1), Krippendorff's alpha (interval)
Events                : tolerance-window matching -> precision, recall, F1
Uncertainty           : cluster (block) bootstrap CI, resampling whole sessions/blocks
"""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


# --------------------------------------------------------------- categorical

def confusion(y_true: Sequence, y_pred: Sequence, labels: Optional[Sequence] = None):
    labels = list(labels) if labels is not None else sorted(set(y_true) | set(y_pred))
    idx = {l: i for i, l in enumerate(labels)}
    m = np.zeros((len(labels), len(labels)), int)
    for t, p in zip(y_true, y_pred):
        m[idx[t], idx[p]] += 1
    return m, labels


def classification_report(y_true: Sequence, y_pred: Sequence, labels: Optional[Sequence] = None) -> Dict:
    m, labels = confusion(y_true, y_pred, labels)
    per = {}
    for i, l in enumerate(labels):
        tp, fp, fn = m[i, i], m[:, i].sum() - m[i, i], m[i, :].sum() - m[i, i]
        p = tp / (tp + fp) if tp + fp else None
        r = tp / (tp + fn) if tp + fn else None
        f = 2 * p * r / (p + r) if p and r else (0.0 if p is not None and r is not None else None)
        per[l] = {"precision": p, "recall": r, "f1": f, "support": int(m[i, :].sum())}
    f1s = [v["f1"] for v in per.values() if v["support"] > 0 and v["f1"] is not None]
    n = m.sum()
    return {"labels": labels, "confusion": m.tolist(), "n": int(n),
            "accuracy": float(np.trace(m) / n) if n else None,
            "macro_f1": float(np.mean(f1s)) if f1s else None,
            "kappa": cohen_kappa(y_true, y_pred, labels), "per_class": per}


def cohen_kappa(a: Sequence, b: Sequence, labels: Optional[Sequence] = None) -> Optional[float]:
    m, _ = confusion(a, b, labels)
    n = m.sum()
    if n == 0:
        return None
    po = np.trace(m) / n
    pe = float((m.sum(0) * m.sum(1)).sum()) / n ** 2
    return float((po - pe) / (1 - pe)) if pe < 1 else None


def krippendorff_alpha(units: List[List], level: str = "nominal") -> Optional[float]:
    """units: one list of ratings per unit (None/missing allowed; >= 2 ratings needed).

    level 'nominal' (categories) or 'interval' (numbers). Krippendorff (2011).
    """
    data = [[v for v in u if v is not None] for u in units]
    data = [u for u in data if len(u) >= 2]
    if not data:
        return None
    values = sorted({v for u in data for v in u}, key=lambda x: (str(type(x)), x))
    if level == "nominal":
        delta = lambda a, b: 0.0 if a == b else 1.0
    elif level == "interval":
        delta = lambda a, b: (float(a) - float(b)) ** 2
    else:
        raise ValueError(level)
    # coincidence matrix
    o = defaultdict(float)
    for u in data:
        m = len(u)
        for i in range(m):
            for j in range(m):
                if i != j:
                    o[(u[i], u[j])] += 1.0 / (m - 1)
    n_c = defaultdict(float)
    for (c, _), w in o.items():
        n_c[c] += w
    n = sum(n_c.values())
    d_o = sum(w * delta(c, k) for (c, k), w in o.items()) / n
    d_e = sum(n_c[c] * n_c[k] * delta(c, k) for c in values for k in values) / (n * (n - 1))
    return float(1 - d_o / d_e) if d_e > 0 else None


# ---------------------------------------------------------------- continuous

def agreement(a: Sequence[float], b: Sequence[float]) -> Dict[str, Optional[float]]:
    """Method b vs reference a: MAE, bias (b - a), Bland-Altman 95% limits, ICC(2,1)."""
    x = np.asarray(a, float); y = np.asarray(b, float)
    ok = ~(np.isnan(x) | np.isnan(y))
    x, y = x[ok], y[ok]
    if len(x) < 3:
        return {"n": int(len(x)), "mae": None, "bias": None, "loa_low": None, "loa_high": None, "icc21": None}
    d = y - x
    sd = float(np.std(d, ddof=1))
    return {"n": int(len(x)), "mae": float(np.mean(np.abs(d))), "bias": float(np.mean(d)),
            "loa_low": float(np.mean(d) - 1.96 * sd), "loa_high": float(np.mean(d) + 1.96 * sd),
            "icc21": icc_2_1(np.column_stack([x, y]))}


def icc_2_1(ratings: np.ndarray) -> Optional[float]:
    """ICC(2,1): two-way random effects, absolute agreement, single rater (Shrout & Fleiss 1979).
    ratings: (subjects, raters)."""
    r = np.asarray(ratings, float)
    n, k = r.shape
    if n < 2 or k < 2:
        return None
    gm = r.mean()
    ssr = k * np.sum((r.mean(1) - gm) ** 2)
    ssc = n * np.sum((r.mean(0) - gm) ** 2)
    sst = np.sum((r - gm) ** 2)
    sse = sst - ssr - ssc
    msr, msc, mse = ssr / (n - 1), ssc / (k - 1), sse / ((n - 1) * (k - 1))
    den = msr + (k - 1) * mse + k * (msc - mse) / n
    return float((msr - mse) / den) if den > 0 else None


# -------------------------------------------------------------------- events

def match_events(true_t: Sequence[float], pred_t: Sequence[float], tol_s: float) -> Dict:
    """One-to-one matching of predicted to true event times within +-tol_s (closest first)."""
    T = sorted(true_t); P = sorted(pred_t)
    pairs = sorted((abs(p - t), i, j) for i, t in enumerate(T) for j, p in enumerate(P) if abs(p - t) <= tol_s)
    used_t, used_p, lags = set(), set(), []
    for d, i, j in pairs:
        if i in used_t or j in used_p:
            continue
        used_t.add(i); used_p.add(j); lags.append(P[j] - T[i])
    tp = len(used_t)
    prec = tp / len(P) if P else None
    rec = tp / len(T) if T else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec is not None and rec is not None else None)
    return {"tp": tp, "fp": len(P) - tp, "fn": len(T) - tp, "precision": prec, "recall": rec, "f1": f1,
            "median_lag_s": float(np.median(lags)) if lags else None}


# --------------------------------------------------------------- uncertainty

def cluster_bootstrap(clusters: List, stat: Callable[[List], Optional[float]], n_boot: int = 2000,
                      seed: int = 0, level: float = 0.95) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    """Point estimate and percentile CI, resampling whole clusters (sessions, or blocks of
    minutes) so that correlation inside a cluster is respected."""
    est = stat(clusters)
    if est is None or len(clusters) < 2:
        return est, None, None
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = [clusters[i] for i in rng.integers(0, len(clusters), len(clusters))]
        v = stat(pick)
        if v is not None:
            vals.append(v)
    if not vals:
        return est, None, None
    a = (1 - level) / 2
    return est, float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))


def blocks(seq: Sequence, size: int) -> List[List]:
    return [list(seq[i:i + size]) for i in range(0, len(seq), size)]
