"""Longitudinal Teaching Strategy Analytics across lectures (class-level, exploratory).

    python analyze_strategies.py [--polls polls.csv] [--sessions 3 4 5]

Pools each lecture's event-aligned effect (Delta) per event type / indicator / zone with a
DerSimonian-Laird random-effects model (pooled effect, 95% CI, I^2 heterogeneity), and, if
class-level poll/quiz summaries are given (session_id,item,n_responses,pct_correct), relates
lecture-level indicators to outcomes with a Spearman correlation and a lecture bootstrap CI.
Associations only: no causal claims; posture is not attention; speech is not engagement.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import storage  # noqa: E402
from ceapp.config import load_config, project_path  # noqa: E402
from ceapp.research import strategy as fst  # noqa: E402


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=str(project_path(cfg["storage"]["database"])))
    ap.add_argument("--polls")
    ap.add_argument("--sessions", nargs="*", type=int)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "strategy_longitudinal.json"))
    a = ap.parse_args()
    k = cfg["privacy"]["min_group_size"]
    con = storage.connect(Path(a.db))
    polls = fst.read_polls(Path(a.polls), k) if a.polls else None
    res = fst.longitudinal(con, k, polls, a.sessions)
    for p in res["pooled"]:
        ci = f"[{p['ci'][0]:+.1f}, {p['ci'][1]:+.1f}]" if p["ci"] else "(1 lecture)"
        i2 = f"I2={p['I2']:.0%}" if p["I2"] is not None else ""
        print(f"{p['event_type']:28s} {p['indicator']:13s} {p['zone']:7s} lectures={p['lectures']:2d} "
              f"events={p['events']:3d} pooled={p['pooled']:+.2f} {ci} {i2}")
    if res["polls"]:
        print("polls:", res["polls"])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
