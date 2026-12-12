"""Teaching Strategy Response Analytics (extends F1 context and F4 teacher-student response).

Question it helps with: which teaching activities are followed by measurable changes in
OBSERVABLE class-level behaviour (head raised, head lowered, orientation, movement,
class speech)? It describes associations in time. It does not show that an activity
caused a change, and it does not measure attention, engagement or learning.

Inputs (all class-level):
  - per-frame class series s_j(t) for indicator j (share of measured students, or mean
    movement; frames with fewer than k measured students and suppressed minutes are NaN);
  - per-frame zone series (front/middle/back), same rules per zone;
  - 10 s class-speech share from audio, if approved;
  - activity segments and events: from INDEPENDENT instructor/observer annotations
    (preferred, source="annotated") or inferred from the multimodal phase (source="inferred").

Definitions (event e at time t_e, grid step h = 5 s, windows: pre P, post Q, lag L):

  baseline        b_e   = mean s(t) for t in [t_e - P, t_e)
  response curve  r_e(tau) = mean s(t) for t in [t_e + tau, t_e + tau + h) - b_e,  tau in [-P, Q)
  mean curve      R(tau) = mean_e r_e(tau);  95% CI by cluster bootstrap over events, where events
                  whose windows overlap form one cluster (block bootstrap)
  effect          Delta_e = mean s on [t_e + L, t_e + L + W) - b_e;  Delta = mean_e Delta_e
                  (W = effect_window_s, default 30 s: the short-term response; the curve itself
                  runs to Q so slower or longer responses are still visible)
  noise band      +/- z * sigma * sqrt((1 + rho) / (1 - rho)) / sqrt(B), where sigma and rho are the
                  noise SD and lag-1 autocorrelation of the series around a running median (so
                  slow teaching-phase level changes are not counted as noise) and B is the number
                  of independent event clusters (the band is for the MEAN curve)
  latency         first tau >= 0 where |R| exceeds the band for >= 2 consecutive bins
  magnitude       R at the bin of largest |R| after the latency (signed)
  duration        length of the first contiguous run outside the band, starting at the latency
  recovery time   time from the peak until R is back inside the band (None = not within Q)
                  (latency/magnitude/duration/recovery are reported only if the response differs
                  from the context-matched baseline at p < alpha; otherwise "no detectable response")
  context-matched baseline
                  pseudo-events at random times inside segments of the SAME activity as the
                  real events' context, at least avoid_s (30 s) from any real event; Delta_null
                  over 500 draws;
                  excess = Delta - mean(Delta_null); p = share of |Delta_null - mean| >= |excess|
                  (the series' own autocorrelation is kept, so no independence is assumed)
  between activities
                  per published minute, indicator level by activity; difference of means between
                  two activities with a 5-minute block bootstrap CI

Privacy and stability: per-lecture summaries need >= min_events events (default 3) and are
flagged "few events" below reliable_events (default 8): pool them across lectures
(random_effects) before interpreting. Zone curves only use frames from zones that were
published in that minute. Everything is class- or zone-level.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

ACTIVITIES = ("board_teaching", "presentation", "questioning", "group_discussion",
              "independent_problem_solving", "transition")
ACTIVITY_PHASE = {"board_teaching": "lecture", "presentation": "lecture", "questioning": "qa",
                  "group_discussion": "discussion", "independent_problem_solving": "individual_work",
                  "transition": "transition"}
PHASE_ACTIVITY = {"qa": "questioning", "discussion": "group_discussion",
                  "individual_work": "independent_problem_solving", "transition": "transition"}
LABELS = {"board_teaching": "Board teaching", "presentation": "Presentation (slides)",
          "questioning": "Questioning", "group_discussion": "Group discussion",
          "independent_problem_solving": "Independent problem solving", "transition": "Transition"}

Segment = Tuple[float, float, str]
Event = Tuple[float, str]


# ------------------------------------------------------------- reference data

def read_segments(path: Path) -> List[Segment]:
    out = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            act = r["activity"].strip().lower()
            if act not in ACTIVITIES:
                raise ValueError(f"{path}: unknown activity '{act}' (use {ACTIVITIES})")
            s, e = float(r["start_s"]), float(r["end_s"])
            if e <= s:
                raise ValueError(f"{path}: segment {s}-{e} ends before it starts")
            out.append((s, e, act))
    return sorted(out)


def read_events(path: Path) -> List[Event]:
    with open(path, newline="", encoding="utf-8") as f:
        return sorted((float(r["t_s"]), r["event"].strip().lower()) for r in csv.DictReader(f))


def onset_events(segments: Sequence[Segment]) -> List[Event]:
    """Each activity segment start is an event 'start:<activity>'."""
    return [(s, f"start:{a}") for s, _, a in segments]


def infer_segments(minute_phases: Dict[int, str], slide_times: Sequence[float]) -> List[Segment]:
    """Weak fallback when no annotation exists: runs of the multimodal phase per minute.
    Lecture minutes within 2 min of a slide change are 'presentation', other lecture
    minutes 'board_teaching'. Marked source='inferred' everywhere it is used."""
    out: List[Segment] = []
    for m in sorted(minute_phases):
        ph = minute_phases[m]
        if ph == "lecture":
            near = any(abs(t - (m * 60 + 30)) <= 120 for t in slide_times)
            act = "presentation" if near else "board_teaching"
        else:
            act = PHASE_ACTIVITY.get(ph, "transition")
        if out and out[-1][2] == act and abs(out[-1][1] - m * 60) < 1e-6:
            out[-1] = (out[-1][0], (m + 1) * 60.0, act)
        else:
            out.append((m * 60.0, (m + 1) * 60.0, act))
    return out


def activity_at(segments: Sequence[Segment], t: float) -> Optional[str]:
    for s, e, a in segments:
        if s <= t < e:
            return a
    return None


# ---------------------------------------------------------------- series math

def resample(times: Sequence[float], values: Sequence[float], h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Mean of values in consecutive bins of h seconds (NaN where no valid value)."""
    t = np.asarray(times, float)
    v = np.asarray(values, float)
    if len(t) == 0:
        return np.array([]), np.array([])
    k = np.floor(t / h).astype(int)
    n = k.max() + 1
    sums, cnt = np.zeros(n), np.zeros(n)
    ok = np.isfinite(v)
    np.add.at(sums, k[ok], v[ok])
    np.add.at(cnt, k[ok], 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = np.where(cnt > 0, sums / np.maximum(cnt, 1), np.nan)
    return (np.arange(n) + 0.5) * h, out


def lag1(x: np.ndarray) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 5 or np.std(x) == 0:
        return 0.0
    xc = x - x.mean()
    return float(np.clip(np.sum(xc[1:] * xc[:-1]) / np.sum(xc * xc), 0.0, 0.95))


def _window(grid_t: np.ndarray, s: np.ndarray, a: float, b: float) -> np.ndarray:
    sel = (grid_t >= a) & (grid_t < b)
    return s[sel]


def event_curves(grid_t: np.ndarray, s: np.ndarray, events: Sequence[float], pre: float, post: float,
                 h: float, min_valid: float = 0.6):
    """Matrix (events x taus) of baseline-subtracted curves; rows with too little data dropped."""
    taus = np.arange(-pre, post, h)
    rows, kept = [], []
    for te in events:
        base = _window(grid_t, s, te - pre, te)
        if np.isfinite(base).sum() < max(2, min_valid * len(base)):
            continue
        b = np.nanmean(base)
        r = np.array([np.nanmean(w) if np.isfinite(w := _window(grid_t, s, te + tau, te + tau + h)).any()
                      else np.nan for tau in taus]) - b
        if np.isfinite(r).mean() < min_valid:
            continue
        rows.append(r)
        kept.append(te)
    return taus, (np.vstack(rows) if rows else np.zeros((0, len(taus)))), kept


def clusters(times: Sequence[float], span: float) -> List[List[int]]:
    """Group events whose analysis windows overlap (gap < span) - blocks for the bootstrap."""
    out: List[List[int]] = []
    last = -1e18
    for i, t in enumerate(times):
        if out and t - last < span:
            out[-1].append(i)
        else:
            out.append([i])
        last = t
    return out


def block_bootstrap(curves: np.ndarray, blocks: List[List[int]], stat, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = [i for b in rng.integers(0, len(blocks), len(blocks)) for i in blocks[b]]
        vals.append(stat(curves[pick]))
    return np.asarray(vals)


def delta_interval(deltas: np.ndarray, blocks: List[List[int]], seed: int = 0, few: int = 20):
    """95% CI of the mean event effect, respecting clusters of overlapping events.

    With many clusters (>= few, default 20): percentile bootstrap over clusters. With fewer
    the bootstrap under-covers (validate_strategy.py: 0.85 with 4 clusters; with 12 independent
    events it excluded 0 in 10% of no-effect runs instead of 5%), so a t interval on cluster
    means with (B - 1) degrees of freedom is used instead."""
    from .uncertainty import t_quantile
    d = np.asarray(deltas, float)
    B = len(blocks)
    if B < 2:
        return (float("nan"), float("nan"))
    if B >= few:
        rng = np.random.default_rng(seed)
        bs = [float(np.nanmean(d[[i for b in pick for i in blocks[b]]]))
              for pick in rng.integers(0, B, (1000, B))]
        return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))
    means = np.array([np.nanmean(d[b]) for b in blocks])
    w = np.array([len(b) for b in blocks], float)
    mu = float(np.sum(w * means) / w.sum())
    # cluster-robust SE of a weighted mean (ratio estimator), t with B-1 df
    se = float(np.sqrt(B / (B - 1) * np.sum((w * (means - mu)) ** 2)) / w.sum())
    q = t_quantile(0.975, B - 1)
    return (mu - q * se, mu + q * se)


def response_metrics(taus: np.ndarray, R: np.ndarray, band: float, h: float) -> Dict[str, Optional[float]]:
    post = taus >= 0
    tp, rp = taus[post], R[post]
    out = {"latency_s": None, "magnitude": None, "duration_s": None, "recovery_s": None}
    above = np.abs(np.nan_to_num(rp)) > band
    start = None
    for i in range(len(above) - 1):
        if above[i] and above[i + 1]:
            start = i
            break
    if start is None:
        return out
    end = start
    while end < len(above) and above[end]:
        end += 1
    seg = rp[start:]
    peak = start + int(np.nanargmax(np.abs(seg)))
    out["latency_s"] = float(tp[start])
    out["magnitude"] = float(rp[peak])
    out["duration_s"] = float((end - start) * h)
    back = [i for i in range(peak, len(rp)) if np.isfinite(rp[i]) and abs(rp[i]) <= band]
    out["recovery_s"] = float(tp[back[0]] - tp[peak]) if back else None
    return out


# --------------------------------------------------------------- the analysis

class StrategyAnalyzer:
    def __init__(self, cfg: Dict):
        s = cfg.get("strategy", {})
        self.pre, self.post, self.lag = s.get("pre_s", 30), s.get("post_s", 90), s.get("lag_s", 5)
        self.h = s.get("bin_s", 5)
        self.min_events = s.get("min_events", 3)
        self.reliable_events = s.get("reliable_events", 8)
        self.avoid_s = s.get("avoid_s", 30)
        self.n_null = s.get("n_null", 500)
        self.z = s.get("band_z", 2.0)
        self.seed = s.get("seed", 0)
        self.alpha = s.get("alpha", 0.05)
        # primary effect window [lag, lag + effect_window_s): short-term response (pre-register it)
        self.eff_end = min(self.post, self.lag + s.get("effect_window_s", 30))

    def analyse_event_type(self, grid_t: np.ndarray, s: np.ndarray, times: Sequence[float],
                           context_segments: Sequence[Segment], context_activity: Optional[str],
                           avoid: Sequence[float]) -> Optional[Dict]:
        taus, C, kept = event_curves(grid_t, s, times, self.pre, self.post, self.h)
        if len(kept) < self.min_events:
            return None
        R = np.nanmean(C, axis=0)
        blocks = clusters(kept, self.pre + self.post)
        boot = block_bootstrap(C, blocks, lambda c: np.nanmean(c, axis=0), seed=self.seed)
        lo, hi = np.nanpercentile(boot, [2.5, 97.5], axis=0)
        # Noise model of the series around a running median (so teaching-phase level changes do not
        # count as autocorrelated noise), then the band for the MEAN curve of n events:
        # z * sigma * sqrt((1 + rho) / (1 - rho)) / sqrt(n_blocks).
        from .changepoint import noise_model
        fin = s[np.isfinite(s)]
        sigma, rho = noise_model(fin, 13) if len(fin) > 10 else (float(np.nanstd(s)), 0.0)
        band = self.z * sigma * math.sqrt((1 + rho) / (1 - rho)) / math.sqrt(max(len(blocks), 1))
        post_sel = (taus >= self.lag) & (taus < self.eff_end)
        deltas = np.nanmean(C[:, post_sel], axis=1)
        delta = float(np.nanmean(deltas))
        met = response_metrics(taus, R, band, self.h)
        # Context-matched baseline: pseudo-events inside the same activity, away from real events
        null = self._matched_null(grid_t, s, len(kept), context_segments, context_activity, avoid)
        res = {"n_events": len(kept), "n_blocks": len(blocks), "delta": delta,
               "delta_ci": delta_interval(deltas, blocks, self.seed + 1),
               "band": band, "rho": rho, "taus": taus, "curve": R, "curve_lo": lo, "curve_hi": hi, **met}
        if null is not None and len(null):
            mu = float(np.mean(null))
            res["matched_null_mean"] = mu
            res["excess"] = delta - mu
            res["matched_p"] = float((1 + np.sum(np.abs(null - mu) >= abs(delta - mu))) / (1 + len(null)))
            res["n_null"] = len(null)
        else:
            res["matched_null_mean"] = res["excess"] = res["matched_p"] = None
            res["n_null"] = 0
        # Shape metrics (latency, peak, duration, recovery) are reported only when the response is
        # distinguishable from the context-matched baseline (p < alpha). Otherwise a band crossing
        # somewhere in 18 post-event bins happens by chance in ~38% of no-effect lectures
        # (validate_strategy.py).
        res["detected"] = bool(res["matched_p"] is not None and res["matched_p"] < self.alpha)
        if not res["detected"]:
            for k_ in ("latency_s", "magnitude", "duration_s", "recovery_s"):
                res[k_] = None
        return res

    def _matched_null(self, grid_t, s, n_events, segments, activity, avoid):
        rng = np.random.default_rng(self.seed + 7)
        segs = [(a, b) for a, b, act in segments if (activity is None or act == activity)
                and b - a > self.pre + self.post]
        if not segs:
            return None
        lens = np.array([b - a - self.pre - self.post for a, b in segs])
        out = []
        tries = 0
        while len(out) < self.n_null and tries < self.n_null * 5:
            tries += 1
            times = []
            for _ in range(n_events):
                i = rng.choice(len(segs), p=lens / lens.sum())
                t = segs[i][0] + self.pre + rng.uniform(0, lens[i])
                if all(abs(t - a) > self.avoid_s for a in avoid):
                    times.append(t)
            if len(times) < max(3, n_events // 2):
                continue
            _, C, kept = event_curves(grid_t, s, times, self.pre, self.post, self.h)
            if len(kept) < 3:
                continue
            taus = np.arange(-self.pre, self.post, self.h)
            sel = (taus >= self.lag) & (taus < self.eff_end)
            out.append(float(np.nanmean(np.nanmean(C[:, sel], axis=1))))
        return np.asarray(out)

    def between_activities(self, minute_rows: List[Dict], segments: Sequence[Segment], indicator: str,
                           a1: str, a2: str) -> Optional[Dict]:
        """Difference of per-minute indicator means between two activities (published minutes only),
        5-minute block bootstrap CI."""
        def vals(act):
            return [(r["minute"], r[indicator]) for r in minute_rows
                    if r.get(indicator) is not None and activity_at(segments, r["minute"] * 60 + 30) == act]
        v1, v2 = vals(a1), vals(a2)
        if len(v1) < 3 or len(v2) < 3:
            return None
        d = float(np.mean([x for _, x in v1]) - np.mean([x for _, x in v2]))
        rng = np.random.default_rng(self.seed + 3)
        b1 = _blocks_of(v1)
        b2 = _blocks_of(v2)
        boots = []
        for _ in range(1000):
            s1 = [x for k in rng.integers(0, len(b1), len(b1)) for x in b1[k]]
            s2 = [x for k in rng.integers(0, len(b2), len(b2)) for x in b2[k]]
            boots.append(np.mean(s1) - np.mean(s2))
        return {"indicator": indicator, "a": a1, "b": a2, "n_a": len(v1), "n_b": len(v2), "diff": d,
                "ci": (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))}


def _blocks_of(v: List[Tuple[int, float]], size: int = 5) -> List[List[float]]:
    out: Dict[int, List[float]] = {}
    for m, x in v:
        out.setdefault(m // size, []).append(x)
    return list(out.values())


# ------------------------------------------------------ across lectures (pooling)

def random_effects(estimates: Sequence[float], ses: Sequence[float]) -> Optional[Dict]:
    """DerSimonian-Laird random-effects pooling of per-lecture effects (e.g. Delta per session).
    Returns pooled estimate, 95% CI (Hartung-Knapp, t with k-1 df; the plain DL normal
    interval is also given as ci_dl), tau^2 (between-lecture variance) and I^2."""
    y = np.asarray(estimates, float)
    v = np.asarray(ses, float) ** 2
    ok = np.isfinite(y) & np.isfinite(v) & (v > 0)
    y, v = y[ok], v[ok]
    k = len(y)
    if k < 2:
        return None
    w = 1 / v
    ybar = np.sum(w * y) / np.sum(w)
    q = float(np.sum(w * (y - ybar) ** 2))
    c = np.sum(w) - np.sum(w ** 2) / np.sum(w)
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    ws = 1 / (v + tau2)
    mu = float(np.sum(ws * y) / np.sum(ws))
    se = float(math.sqrt(1 / np.sum(ws)))
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    # Hartung-Knapp(-Sidik-Jonkman) interval: with few lectures the DL normal interval is too
    # narrow; HK rescales the variance by the weighted residual spread and uses t(k-1).
    from .uncertainty import t_quantile
    hk_var = float(np.sum(ws * (y - mu) ** 2) / ((k - 1) * np.sum(ws)))
    hk_se = math.sqrt(max(hk_var, se ** 2 * 1e-6))
    hk = t_quantile(0.975, k - 1) * hk_se
    return {"k": k, "pooled": mu, "ci": (mu - hk, mu + hk), "ci_dl": (mu - 1.96 * se, mu + 1.96 * se),
            "tau2": tau2, "I2": i2, "Q": q}


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return None
    rx = np.argsort(np.argsort(x[ok])).astype(float)
    ry = np.argsort(np.argsort(y[ok])).astype(float)
    if np.std(rx) == 0 or np.std(ry) == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


def read_polls(path: Path, k: int) -> List[Dict]:
    """Voluntary anonymous polls / quizzes, CLASS-LEVEL summaries only:
       session_id,item,n_responses,pct_correct[,mean_score]
    Rows with fewer than k responses are rejected (a small group could be identified)."""
    out, rejected = [], 0
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            n = int(r["n_responses"])
            if n < k:
                rejected += 1
                continue
            out.append({"session_id": int(r["session_id"]), "item": r["item"], "n_responses": n,
                        "pct_correct": float(r["pct_correct"]) if r.get("pct_correct") not in (None, "") else None,
                        "mean_score": float(r["mean_score"]) if r.get("mean_score") not in (None, "") else None})
    if rejected:
        print(f"polls: {rejected} row(s) with fewer than {k} responses were ignored (privacy)")
    return out


# --------------------------------------------------- longitudinal (many lectures)

def longitudinal(con, k: int, polls: Optional[List[Dict]] = None, session_ids: Optional[Sequence[int]] = None) -> Dict:
    """Pool per-lecture results across lectures (random effects) and relate lecture-level
    indicators to class-level poll/quiz outcomes (Spearman, session bootstrap). Exploratory."""
    q = "SELECT session_id, event_type, indicator, zone, n_events, delta, ci_low, ci_high FROM strategy_responses"
    rows = con.execute(q).fetchall()
    if session_ids:
        rows = [r for r in rows if r[0] in set(session_ids)]
    groups: Dict[Tuple[str, str, str], List] = {}
    for sid, et, ind, zone, n, d, lo, hi in rows:
        if d is None or lo is None or hi is None:
            continue
        groups.setdefault((et, ind, zone), []).append((sid, n, d, max((hi - lo) / (2 * 1.96), 1e-6)))
    pooled = []
    for (et, ind, zone), items in sorted(groups.items()):
        re = random_effects([d for _, _, d, _ in items], [se for _, _, _, se in items])
        pooled.append({"event_type": et, "indicator": ind, "zone": zone, "lectures": len(items),
                       "events": int(sum(n for _, n, _, _ in items)),
                       "pooled": re["pooled"] if re else items[0][2],
                       "ci": re["ci"] if re else None, "I2": re["I2"] if re else None,
                       "tau2": re["tau2"] if re else None})
    out = {"pooled": pooled, "polls": None}
    if polls:
        per_s: Dict[int, List[float]] = {}
        for p in polls:
            if p["n_responses"] >= k and p["pct_correct"] is not None:
                per_s.setdefault(p["session_id"], []).append(p["pct_correct"])
        lect = {sid: v for sid, v in con.execute(
            "SELECT session_id, AVG(head_up_pct) FROM minutes WHERE insufficient=0 GROUP BY session_id")}
        sids = [s for s in per_s if s in lect and lect[s] is not None]
        x = [lect[s] for s in sids]
        y = [float(np.mean(per_s[s])) for s in sids]
        rho = spearman(x, y)
        ci = None
        if rho is not None and len(sids) >= 5:
            rng = np.random.default_rng(0)
            bs = []
            for _ in range(2000):
                idx = rng.integers(0, len(sids), len(sids))
                r = spearman([x[i] for i in idx], [y[i] for i in idx])
                if r is not None:
                    bs.append(r)
            ci = (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else None
        out["polls"] = {"lectures": len(sids), "indicator": "mean head-raised % per lecture",
                        "outcome": "mean % correct (class-level)", "spearman": rho, "ci": ci,
                        "note": "exploratory association across lectures; not causal; needs >= 10 lectures"}
    return out
