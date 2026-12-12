"""Read-only, class-level teaching strategy pilot analysis (standard library only)."""
import argparse
import csv
import json
import math
import random
import statistics
from collections import defaultdict

PHASES = {"board", "presentation", "questioning", "discussion", "independent_work"}
METRICS = {"head_up_pct", "facing_front_pct", "looking_down_pct"}
MIN_K = 5

def analyse(rows, annotations, metric="head_up_pct", window=3, seed=42):
    """Compare adjacent, nonoverlapping minute windows at independently annotated transitions.
    Input must be an approved, disclosure-reviewed class-only export with certified
    per-metric contributor lower bounds. No raw media or individual data accepted.
    """
    if metric not in METRICS or not isinstance(window, int) or window < 1:
        raise ValueError("Unsupported metric or window")
    data = {}
    for r in rows:
        m = int(r["minute"])
        if m in data or m < 0:
            raise ValueError("Duplicate or negative minute")
        data[m] = None
        if str(r.get("insufficient", "")) != "0":
            continue
        try:
            n = float(r[metric + "_valid_lower_bound"])
            v = float(r[metric])
        except (ValueError, TypeError, KeyError):
            continue
        if math.isfinite(n) and n >= MIN_K and math.isfinite(v) and 0 <= v <= 100:
            data[m] = v
    phases = {}
    for r in annotations:
        m, p = int(r["minute"]), r["phase"]
        if m < 0 or m in phases or p not in PHASES:
            raise ValueError("Invalid independent annotation")
        phases[m] = p
    groups = defaultdict(list)
    used = set()
    for m in sorted(phases):
        before, after = phases.get(m-1), phases[m]
        if before is None or before == after:
            continue
        pre, post = list(range(m-window,m)), list(range(m,m+window))
        span = pre + post
        if used.intersection(span):
            continue
        if any(data.get(t) is None for t in span):
            continue
        if any(phases.get(t) != before for t in pre) or any(phases.get(t) != after for t in post):
            continue
        groups[(before,after)].append(statistics.mean(data[t] for t in post)-statistics.mean(data[t] for t in pre))
        used.update(span)
    # No exact timestamps, individual events, or small event groups in output.
    return [{"from": a, "to": b, "n_transitions": len(v),
             "mean_delta_pp": round(statistics.mean(v), 2),
             "median_delta_pp": round(statistics.median(v), 2)}
            for (a,b),v in sorted(groups.items()) if len(v)>=5]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aggregates", required=True)
    p.add_argument("--annotations", required=True)
    p.add_argument("--metric", choices=sorted(METRICS), default="head_up_pct")
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--approved-export", action="store_true", required=True)
    a=p.parse_args()
    with open(a.aggregates, newline="", encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    with open(a.annotations, newline="", encoding="utf-8") as f:
        annotations=list(csv.DictReader(f))
    print(json.dumps({"metric":a.metric,"window_minutes":a.window,
          "interpretation":"Descriptive association only; no causal or learning claim",
          "results":analyse(rows,annotations,a.metric,a.window)}, indent=2))

if __name__ == "__main__":
    main()
