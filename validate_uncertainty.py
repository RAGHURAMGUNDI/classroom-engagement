"""Coverage check of the per-minute interval (review issue 6). SIMULATED data only.

Each simulated student has their own propensity p_i ~ Beta(4, 1.5) to show the
posture, and their frame-to-frame probabilities follow a logit-AR(1) process
(rho = 0.97 at 2 frames/s, i.e. strong persistence), like real posture.
The estimand is the expected share for students drawn from this population.
For each class size N and track fragmentation f (each person's track split
into f ids), we compute how often the 95% interval contains the true value:

- "wilson (old)": Wilson interval with n = mean people per frame (the earlier method)
- "cluster, no correction": person-clustered ratio estimator, ids treated as people
- "cluster + fragmentation correction (current)": the method in uncertainty.py

    python validate_uncertainty.py [--reps 1000]
Writes outputs/uncertainty_coverage.csv. Simulated: says nothing about pose errors.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp.research.uncertainty import ShareWithUncertainty, wilson_interval  # noqa: E402


def population_truth(rng, n=400_000, sd=1.5):
    p = rng.beta(4, 1.5, n)
    z = rng.normal(size=n)
    return float(np.mean(1 / (1 + np.exp(-(np.log(p / (1 - p)) + sd * z)))))


def one_minute(rng, n_people, frag, frames=120, rho=0.97, sd=1.5):
    p = rng.beta(4, 1.5, n_people)
    z = np.zeros((n_people, frames))
    z[:, 0] = rng.normal(size=n_people)
    for t in range(1, frames):
        z[:, t] = rho * z[:, t - 1] + np.sqrt(1 - rho ** 2) * rng.normal(size=n_people)
    probs = 1 / (1 + np.exp(-(np.log(p / (1 - p))[:, None] + sd * z)))
    seg = (np.arange(frames) * frag) // frames
    acc = ShareWithUncertainty()
    for t in range(frames):
        ids = [(i, int(seg[t])) for i in range(n_people)]
        acc.add_frame(probs[:, t].tolist(), ids)
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    truth = population_truth(rng)
    rows = []
    print(f"true population share = {truth:.4f}   (simulated, {a.reps} minutes per cell)")
    print(f"{'N':>3} {'frag':>4} | {'wilson(old)':>16} | {'cluster raw':>16} | {'cluster+corr':>16}")
    for n in (5, 8, 15, 30):
        for frag in (1, 2, 4):
            hits = {"wilson": [], "raw": [], "corr": []}
            width = {"wilson": [], "raw": [], "corr": []}
            for _ in range(a.reps):
                acc = one_minute(rng, n, frag)
                share = float(np.mean(acc.frame_shares))
                lo, hi = wilson_interval(share, float(np.mean(acc.frame_n)))
                hits["wilson"].append(lo <= truth <= hi); width["wilson"].append(hi - lo)
                # raw cluster: ids treated as people (no fragmentation correction)
                mp = acc.max_people
                acc.max_people = 10 ** 9
                r, lo, hi, _, _ = acc.cluster_interval()
                hits["raw"].append(lo <= truth <= hi); width["raw"].append(hi - lo)
                acc.max_people = mp
                r, lo, hi, _, _ = acc.cluster_interval()
                hits["corr"].append(lo <= truth <= hi); width["corr"].append(hi - lo)
            row = {"n_people": n, "fragmentation": frag}
            for k in hits:
                row[f"{k}_coverage"] = round(float(np.mean(hits[k])), 3)
                row[f"{k}_width"] = round(float(np.mean(width[k])), 3)
            rows.append(row)
            print(f"{n:>3} {frag:>4} | " + " | ".join(
                f"{row[k + '_coverage']:.3f} w={row[k + '_width']:.2f}" for k in ("wilson", "raw", "corr")))
    out = ROOT / "outputs" / "uncertainty_coverage.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"Saved {out}. Target: coverage close to 0.95 (simulated data, sampling error only).")


if __name__ == "__main__":
    main()
