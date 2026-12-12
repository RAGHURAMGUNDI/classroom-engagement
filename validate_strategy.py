"""Statistical validation of the Teaching Strategy Response metrics on SYNTHETIC series.

Class-level series are simulated as AR(1) noise (lag-1 autocorrelation rho at 5 s bins,
like real minute-to-minute classroom signals) with a known injected response after each
event: delay D, rise, plateau, exponential recovery. Because the truth is known we can
check, over many repetitions:

  A. recovery of latency / magnitude / recovery time, and 95% CI coverage of Delta;
  B. false positives under NO effect: the context-matched test (keeps autocorrelation)
     vs a naive test that treats every post-event bin as an independent observation;
  C. events with overlapping windows (4 clusters of 4): the app's interval (t on cluster
     means when clusters are few) vs a cluster bootstrap vs a plain event bootstrap.

    python validate_strategy.py [--reps 200]
Synthetic data only; says nothing about real classrooms.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp.research import strategy as fst  # noqa: E402

H = 5.0


def series(rng, n_bins, rho, sd, events, D=10.0, M=0.12, hold=20.0, tau=15.0):
    e = np.zeros(n_bins)
    innov = sd * math.sqrt(1 - rho ** 2)
    e[0] = rng.normal(0, sd)
    for i in range(1, n_bins):
        e[i] = rho * e[i - 1] + rng.normal(0, innov)
    t = (np.arange(n_bins) + 0.5) * H
    s = 0.6 + e
    for te in events:
        dt = t - te - D
        resp = np.where(dt < 0, 0, np.where(dt < 5, M * dt / 5, np.where(dt < 5 + hold, M,
                                                                          M * np.exp(-(dt - 5 - hold) / tau))))
        s = s + (resp if M else 0)
    return t, s


def true_delta(D, M, hold, tau, lag, post):
    tt = np.arange(lag, post, 0.1)
    dt = tt - D
    r = np.where(dt < 0, 0, np.where(dt < 5, M * dt / 5, np.where(dt < 5 + hold, M, M * np.exp(-(dt - 5 - hold) / tau))))
    return float(r.mean())


def make_events(rng, n, start, end, min_gap):
    ev, tries = [], 0
    while len(ev) < n and tries < 10000:
        tries += 1
        t = rng.uniform(start, end)
        if all(abs(t - x) >= min_gap for x in ev):
            ev.append(t)
    return sorted(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--rho", type=float, default=0.8)
    a = ap.parse_args()
    rng = np.random.default_rng(1)
    an = fst.StrategyAnalyzer({"strategy": {"n_null": 200, "min_events": 3}})
    segs = [(0.0, 3600.0, "presentation")]
    out = {}

    # A. known response
    lat, mag, rec, cover, det = [], [], [], [], []
    td = true_delta(10, 0.12, 20, 15, an.lag, an.eff_end)
    for _ in range(a.reps):
        ev = make_events(rng, 12, 120, 3400, 200)
        t, s = series(rng, 720, a.rho, 0.05, ev)
        r = an.analyse_event_type(t, s, ev, segs, "presentation", ev)
        lat.append(r["latency_s"]); mag.append(r["magnitude"]); rec.append(r["recovery_s"])
        det.append(r["detected"])
        cover.append(r["delta_ci"][0] <= td <= r["delta_ci"][1])
    lat_ok = [x for x in lat if x is not None]
    out["A_known_response"] = {
        "true": {"delay_s": 10, "magnitude": 0.12, "plateau_s": 20, "decay_tau_s": 15, "delta": round(td, 4)},
        "latency_median_s": float(np.median(lat_ok)) if lat_ok else None,
        "latency_found_pct": 100 * len(lat_ok) / len(lat),
        "magnitude_median": float(np.median([m for m in mag if m is not None])) if any(m is not None for m in mag) else None,
        "recovery_found_pct": 100 * float(np.mean([x is not None for x in rec])),
        "delta_ci_coverage": float(np.mean(cover)),
        "response_detected_pct (power)": 100 * float(np.mean(det))}

    # B. no effect: false positive rates
    fp_matched, fp_naive, fp_ci, fp_lat = [], [], [], []
    for _ in range(a.reps):
        ev = make_events(rng, 12, 120, 3400, 200)
        t, s = series(rng, 720, a.rho, 0.05, ev, M=0.0)
        r = an.analyse_event_type(t, s, ev, segs, "presentation", ev)
        fp_matched.append(r["matched_p"] is not None and r["matched_p"] < 0.05)
        fp_ci.append(not (r["delta_ci"][0] <= 0 <= r["delta_ci"][1]))
        fp_lat.append(r["latency_s"] is not None)
        # naive: all post bins vs all pre bins as independent samples (Welch z)
        pre = np.concatenate([s[(t >= e - an.pre) & (t < e)] for e in ev])
        post = np.concatenate([s[(t >= e + an.lag) & (t < e + an.eff_end)] for e in ev])
        z = (post.mean() - pre.mean()) / math.sqrt(pre.var(ddof=1) / len(pre) + post.var(ddof=1) / len(post))
        fp_naive.append(abs(z) > 1.96)
    out["B_no_effect_false_positive_rate"] = {"context_matched_test": float(np.mean(fp_matched)),
                                              "block_bootstrap_ci_excludes_0": float(np.mean(fp_ci)),
                                              "naive_independent_bins_test": float(np.mean(fp_naive)),
                                              "spurious_latency_found": float(np.mean(fp_lat)),
                                              "nominal": 0.05}

    # C. overlapping windows (events 40-80 s apart): block vs plain event bootstrap
    cov_block, cov_plain, cov_used = [], [], []
    td_c = true_delta(10, 0.12, 20, 15, an.lag, an.eff_end)
    for _ in range(a.reps):
        ev, t0 = [], 200.0
        while t0 < 3300 and len(ev) < 16:
            ev.append(t0)
            t0 += rng.uniform(40, 80) if len(ev) % 4 else rng.uniform(400, 600)
        t, s = series(rng, 720, a.rho, 0.05, ev)
        taus, C, kept = fst.event_curves(t, s, ev, an.pre, an.post, an.h)
        sel = (taus >= an.lag) & (taus < an.eff_end)
        d = np.nanmean(C[:, sel], axis=1)
        # the overlapping responses add up, so the target is the expected Delta given this event
        # pattern: estimate it from a noise-free series with the same events
        t2, s2 = series(np.random.default_rng(0), 720, a.rho, 1e-9, ev)
        _, C2, _ = fst.event_curves(t2, s2, ev, an.pre, an.post, an.h)
        target = float(np.nanmean(np.nanmean(C2[:, sel], axis=1)))
        blocks = fst.clusters(kept, an.pre + an.post)
        bb = [np.nanmean(d[[i for b in pick for i in blocks[b]]]) for pick in
              rng.integers(0, len(blocks), (500, len(blocks)))]
        pb = [np.nanmean(d[rng.integers(0, len(d), len(d))]) for _ in range(500)]
        lo, hi = fst.delta_interval(d, blocks)
        cov_used.append(lo <= target <= hi)
        cov_block.append(np.percentile(bb, 2.5) <= target <= np.percentile(bb, 97.5))
        cov_plain.append(np.percentile(pb, 2.5) <= target <= np.percentile(pb, 97.5))
    out["C_overlapping_events_ci_coverage"] = {"used_by_app (t on cluster means, few clusters)": float(np.mean(cov_used)),
                                               "block_bootstrap": float(np.mean(cov_block)),
                                               "plain_event_bootstrap": float(np.mean(cov_plain)), "nominal": 0.95}
    out["settings"] = {"reps": a.reps, "rho_per_5s_bin": a.rho, "noise_sd": 0.05, "events": 12,
                       "pre_s": an.pre, "post_s": an.post, "lag_s": an.lag,
                       "effect_window": [an.lag, an.eff_end]}
    print(json.dumps(out, indent=1))
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "strategy_validation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
