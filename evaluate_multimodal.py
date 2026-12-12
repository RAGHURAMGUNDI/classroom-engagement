"""Compare vision-only, audio-only and multimodal teaching-phase inference, with ablations.

SIMULATED mode (default) - mechanics and sensitivity checks, NOT real-world evidence:
    python evaluate_multimodal.py --sessions 8 --minutes 30
  Each session has a RANDOM lesson plan (random_schedule). Vision features come from the
  full vision pipeline on the simulator; audio activity from the simulated microphones
  processed by the same AudioActivity code the app uses. Labels = the simulator's true phase.
  The simulator's audio patterns per phase are assumptions shared with the model priors,
  so absolute accuracy here is optimistic by construction; the comparisons between
  conditions (dropout, low SNR, ablations) are the informative part.

REAL mode (after approval) - independent annotations as reference:
    python evaluate_multimodal.py --db outputs/classroom.db --annotations ann/   # files <session_id>_<observer>.csv
  Annotation format as in evaluate_phases.py (start_s,end_s,mode). Minutes where
  observers disagree are not scored.

Protocol: leave-one-session-out (fit on all other sessions, test on the held-out one),
so no minute is scored by a model fitted on its own session. Reports accuracy,
macro-F1 and Cohen's kappa with a session-bootstrap 95% CI, and confusion matrices.
Writes outputs/multimodal_eval.json and docs/multimodal_results.md.
"""

import argparse
import json
import sqlite3
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from ceapp import evaluation as ev  # noqa: E402
from ceapp import privacy  # noqa: E402
from ceapp.audio.activity import AudioActivity  # noqa: E402
from ceapp.audio.simaudio import SimAudio  # noqa: E402
from ceapp.config import load_config, merge  # noqa: E402
from ceapp.pipeline import run, synthetic_source  # noqa: E402
from ceapp.research import multimodal as mm  # noqa: E402
from ceapp.simulate import demo_setup, random_schedule  # noqa: E402

AUDIO_CONDITIONS = {
    "clean": {"snr_db": 25.0},
    "low_snr_8db": {"snr_db": 8.0},
    "dropout_50pct": {"snr_db": 25.0, "dropout_rate": 6.0},
    "room_mic_only": {"snr_db": 25.0, "channels": ("classroom",)},
}


def simulate_session(seed: int, minutes: float):
    sched = random_schedule(minutes, seed)
    over, sim = demo_setup(minutes, 1, seed, schedule=sched)
    db = Path(tempfile.mkdtemp()) / "mm.db"
    over["storage"] = {"database": str(db)}
    over["privacy"] = dict(over["privacy"], retention_days=None)
    over["multimodal"] = {"enabled": False}
    cfg = load_config(overrides=over)
    sid = run(cfg, frames=synthetic_source(minutes, fps=cfg["sampling"]["max_fps"]), source_kind="simulated",
              quiet=True, sim=sim)
    privacy.disable()
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM minutes WHERE session_id=? ORDER BY minute", (sid,))]
    labels = []
    for r in rows:
        votes = Counter(sim.phase_at(r["minute"] * 60 + s) for s in range(0, 60, 5))
        labels.append(votes.most_common(1)[0][0])
    events = {}
    for t, k in sim.events:
        events.setdefault(int(t // 60), []).append(k)
    return {"seed": seed, "sim": sim, "rows": rows, "labels": labels, "events": events, "cfg": cfg}


def audio_minutes(sess, cond: dict, seed: int):
    """Per-minute audio activity for this session under an audio condition (same code path as the app)."""
    kw = {k: v for k, v in cond.items() if k != "channels"}
    sa = SimAudio(sess["sim"], seed=seed, channels=cond.get("channels", ("instructor", "classroom")), **kw)
    act = AudioActivity(sess["cfg"])
    out = {}
    for r in sess["rows"]:
        m = r["minute"]
        for tv, inst, room in sa.frames(m * 60.0, (m + 1) * 60.0):
            if inst is not None or room is not None:
                act.add(tv, inst, room)
        out[m] = act.flush()
    return out


def score(y, p):
    rep = ev.classification_report(y, p, mm.PHASES)
    return {"accuracy": rep["accuracy"], "macro_f1": rep["macro_f1"], "kappa": rep["kappa"],
            "confusion": rep["confusion"], "n": rep["n"]}


def loso(sessions, rows_key, use, smooth, zero_shot=False, drop=()):
    """Leave-one-session-out predictions; returns per-session (truth, prediction) lists."""
    vis = [f for f in mm.VISUAL if f not in drop]
    aud = [f for f in mm.AUDIO if f not in drop]
    per = []
    for i, s in enumerate(sessions):
        train = [x for j, x in enumerate(sessions) if j != i]
        v, a = mm.GaussianPhaseModel(vis), mm.GaussianPhaseModel(aud)
        if not zero_shot:
            tr_rows = [r for t in train for r in t[rows_key]]
            tr_y = [y for t in train for y in t["labels"]]
            ok = [k for k, r in enumerate(tr_rows) if not r.get("insufficient")]
            v.fit([tr_rows[k] for k in ok], [tr_y[k] for k in ok])
            a.fit([tr_rows[k] for k in ok], [tr_y[k] for k in ok])
            a.prior = v.prior
        fus = mm.MultimodalPhaseFusion(v, a, use=use)
        test = [(r, y) for r, y in zip(s[rows_key], s["labels"]) if not r.get("insufficient")]
        res = fus.session([r for r, _ in test], s["events"], smooth=smooth)
        per.append(([y for _, y in test], [x["phase"] for x in res],
                    [x["disagreement"] for x in res], [x["conflict"] for x in res]))
    return per


def summarise(per):
    y = [a for p in per for a in p[0]]
    yh = [a for p in per for a in p[1]]
    out = score(y, yh)
    stat = lambda cl: ev.cohen_kappa([a for c in cl for a in c[0]], [a for c in cl for a in c[1]], mm.PHASES)
    out["kappa_ci_sessions"] = ev.cluster_bootstrap(per, stat, n_boot=500)[1:]
    d = [x for p in per for x in p[2] if x is not None]
    out["mean_disagreement_bits"] = float(np.mean(d)) if d else None
    out["conflict_minutes_pct"] = 100 * float(np.mean([x for p in per for x in p[3]])) if per else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sessions", type=int, default=8)
    ap.add_argument("--minutes", type=float, default=30)
    ap.add_argument("--quick", action="store_true", help="4 sessions x 15 min (CI)")
    a = ap.parse_args()
    if a.quick:
        a.sessions, a.minutes = 4, 15
    t0 = time.time()
    sessions = []
    for k in range(a.sessions):
        s = simulate_session(100 + k, a.minutes)
        for cname, cond in AUDIO_CONDITIONS.items():
            am = audio_minutes(s, cond, seed=500 + k)
            s[f"rows_{cname}"] = [dict(r, **am[r["minute"]]) for r in s["rows"]]
        sessions.append(s)
        print(f"session {k + 1}/{a.sessions} simulated ({time.time() - t0:.0f} s)")

    results = {}
    def add(name, rows_key, use, smooth=True, **kw):
        results[name] = summarise(loso(sessions, rows_key, use, smooth, **kw))
        r = results[name]
        print(f"{name:52s} acc {r['accuracy']:.3f}  macroF1 {r['macro_f1']:.3f}  kappa {r['kappa']:.3f} "
              f"CI {tuple(round(x, 2) if x is not None else None for x in r['kappa_ci_sessions'])}")

    # baseline: the existing rule-based vision phase (round 1), no fitting
    y = [l for s in sessions for r, l in zip(s["rows"], s["labels"]) if not r.get("insufficient")]
    p = [r.get("phase") or "transition" for s in sessions for r in s["rows"] if not r.get("insufficient")]
    results["vision rules (existing F1, no fitting)"] = score(y, p)
    print(f"{'vision rules (existing F1, no fitting)':52s} acc {results['vision rules (existing F1, no fitting)']['accuracy']:.3f}")
    add("vision only (fitted)", "rows_clean", "V")
    add("audio only (fitted)", "rows_clean", "A")
    add("vision + audio (fitted)", "rows_clean", "VA")
    add("vision + audio + instructor events (fitted)", "rows_clean", "VAE")
    add("vision + audio, no temporal smoothing", "rows_clean", "VA", smooth=False)
    add("vision + audio, zero-shot prior parameters", "rows_clean", "VA", zero_shot=True)
    add("vision + audio, audio SNR 8 dB", "rows_low_snr_8db", "VA")
    add("vision + audio, ~50% audio dropout (fallback)", "rows_dropout_50pct", "VA")
    add("vision + audio, room microphone only", "rows_room_mic_only", "VA")
    for grp, feats in {"no instructor-speech feature": ("audio_instructor_pct",),
                       "no class-speech feature": ("audio_class_pct",),
                       "no turn-taking feature": ("audio_turns",),
                       "no movement feature": ("movement",),
                       "no head-lowered feature": ("looking_down_pct",)}.items():
        add(f"ablation: vision + audio, {grp}", "rows_clean", "VA", drop=feats)

    out = {"mode": "SIMULATED", "sessions": a.sessions, "minutes_each": a.minutes, "results": results,
           "note": "Simulated data; the simulator's per-phase audio patterns are shared assumptions. "
                   "Compare conditions, not absolute accuracy."}
    (ROOT / "outputs").mkdir(exist_ok=True)
    (ROOT / "outputs" / "multimodal_eval.json").write_text(json.dumps(out, indent=1, default=str))
    lines = ["# Multimodal phase inference: SIMULATED comparison", "",
             f"Generated by `evaluate_multimodal.py` ({a.sessions} simulated lessons x {a.minutes:.0f} min, random "
             "lesson plans, leave-one-session-out). **Simulated data: the simulator's per-phase speech patterns are "
             "assumptions shared with the model, so absolute numbers are optimistic. Use the differences between "
             "rows.** Real evaluation: independent annotations (docs/validation_protocol.md).", "",
             "| Condition | Accuracy | Macro-F1 | Cohen's kappa (95% CI, sessions) |", "|---|---|---|---|"]
    for k, r in results.items():
        ci = r.get("kappa_ci_sessions") or (None, None)
        cis = f" ({ci[0]:.2f}-{ci[1]:.2f})" if ci[0] is not None else ""
        lines.append(f"| {k} | {r['accuracy']:.3f} | {r['macro_f1']:.3f} | {r['kappa']:.3f}{cis} |")
    best = results["vision + audio (fitted)"]["confusion"]
    lines += ["", "Confusion matrix, vision + audio (rows = true, columns = predicted; order "
              + ", ".join(mm.PHASES) + "):", "", "```"] + [" ".join(f"{v:4d}" for v in row) for row in best] + ["```", ""]
    (ROOT / "docs" / "multimodal_results.md").write_text("\n".join(lines))
    print(f"Saved outputs/multimodal_eval.json and docs/multimodal_results.md ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
