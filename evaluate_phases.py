"""Evaluate the app's INFERRED teaching phases against INDEPENDENT human annotations (issue 5).

    python evaluate_phases.py --session 3 annotations/lesson3_obsA.csv annotations/lesson3_obsB.csv

Annotation CSV (one file per observer, made WITHOUT seeing the app's output):
    start_s,end_s,mode[,observer]
    0,480,lecture
    480,840,individual_work
`mode` is one of: lecture, individual_work, discussion, qa, transition
(or COPUS codes, mapped as in docs/annotation_guidelines.md, with --copus).

What it reports:
- observer vs observer: Cohen's kappa and Krippendorff's alpha per minute (the ceiling
  for any automatic method);
- app vs observer consensus: accuracy, macro-F1, Cohen's kappa, confusion matrix,
  per-phase precision/recall, with a bootstrap CI over 5-minute blocks.

Guards against circular validation:
- only minutes with phase_source = 'inferred' are scored (a schedule given to the app
  is input, not output, and must not be used as the reference);
- a minute is scored only if the observers agree on it (or the majority, with 3+);
- refuses annotation files whose rows match the app's stored phases exactly for all
  minutes (a sign they were copied from the dashboard).
"""

import argparse
import csv
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import evaluation as ev  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.research.context import PHASES  # noqa: E402

# COPUS (Smith et al., 2013, CBE-Life Sciences Education 12:618-627) 2-minute codes -> our phases.
# Student codes take priority because the app observes students. First match wins.
COPUS_MAP = [
    ({"CG", "WG", "OG"}, "discussion"),          # students in groups
    ({"Ind", "WC", "Prd", "TQ"}, "individual_work"),  # individual thinking/working, worksheet, prediction, test/quiz
    ({"SQ", "AnQ", "SP", "CQ", "PQ", "FUp"}, "qa"),   # students asking/answering, presentations; instructor posing/following up
    ({"L", "Lec", "RtW", "D/V"}, "lecture"),       # listening; lecturing, real-time writing, demo/video
    ({"W", "Adm"}, "transition"),                  # waiting, administration
]


def map_copus(codes: str) -> str:
    cs = {c.strip() for c in codes.replace(";", " ").replace(",", " ").split() if c.strip()}
    for keys, phase in COPUS_MAP:
        if cs & keys:
            return phase
    return "transition"


def read_annotation(path: Path, copus: bool):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mode = map_copus(r["mode"]) if copus else r["mode"].strip().lower()
            if mode not in PHASES:
                raise ValueError(f"{path}: unknown mode '{mode}' (use {PHASES}, or --copus)")
            rows.append((float(r["start_s"]), float(r["end_s"]), mode))
    return rows


def label_minutes(rows, minutes):
    """Majority label within each minute (by seconds covered); None if <30 s annotated."""
    out = {}
    for m in minutes:
        cover = Counter()
        for s, e, mode in rows:
            ov = min(e, (m + 1) * 60) - max(s, m * 60)
            if ov > 0:
                cover[mode] += ov
        if cover and sum(cover.values()) >= 30:
            out[m] = cover.most_common(1)[0][0]
    return out


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("annotations", nargs="+")
    ap.add_argument("--session", type=int, required=True)
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--copus", action="store_true", help="mode column holds COPUS codes")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    app = dict(con.execute("SELECT minute, phase FROM minutes WHERE session_id=? AND phase_source='inferred' "
                           "AND phase IS NOT NULL", (a.session,)).fetchall())
    if not app:
        sys.exit("No inferred phases in this session (was a schedule given? then there is nothing to evaluate).")
    obs = [label_minutes(read_annotation(Path(p), a.copus), sorted(app)) for p in a.annotations]
    for i, o in enumerate(obs):
        if o and all(o.get(m) == app[m] for m in app):
            sys.exit(f"{a.annotations[i]} matches the app's output exactly in every minute: "
                     "annotations must be made independently. Not evaluating.")
    report = {"session": a.session, "observers": len(obs), "minutes_inferred": len(app)}
    if len(obs) >= 2:
        common = [m for m in app if all(m in o for o in obs)]
        report["observer_kappa_1v2"] = ev.cohen_kappa([obs[0][m] for m in common], [obs[1][m] for m in common], PHASES)
        report["observer_alpha"] = ev.krippendorff_alpha([[o.get(m) for o in obs] for m in app], "nominal")
    consensus = {}
    for m in app:
        votes = Counter(o[m] for o in obs if m in o)
        if not votes:
            continue
        lab, n = votes.most_common(1)[0]
        if len(obs) == 1 or n > len(obs) / 2 and (len(obs) > 2 or n == len(obs)):
            consensus[m] = lab
    mins = sorted(consensus)
    report["minutes_scored"] = len(mins)
    report["minutes_observers_disagree"] = len([m for m in app if m not in consensus])
    rep = ev.classification_report([consensus[m] for m in mins], [app[m] for m in mins], PHASES)
    report.update({k: rep[k] for k in ("accuracy", "macro_f1", "kappa", "per_class", "confusion", "labels")})
    blocks = ev.blocks(mins, 5)
    stat = lambda bl: ev.cohen_kappa([consensus[m] for b in bl for m in b], [app[m] for b in bl for m in b], PHASES)
    report["kappa_ci_5min_blocks"] = ev.cluster_bootstrap(blocks, stat)[1:]
    print(json.dumps(report, indent=2, default=str))
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
