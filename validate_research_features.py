"""Validate each research feature independently on scenarios with a known answer.

    python validate_research_features.py            # writes docs/validation_report.md

Everything here uses SIMULATED data. These are IMPLEMENTATION CHECKS: the simulator
was written with the same assumptions as the methods (flat floor, fixed seated height,
posture mixes per phase that the phase rules look for), so passing them shows the code
does what it was designed to do, not that it works on real classrooms. Checks marked
"circular" use data generated from the very signatures the method tests for.
Real-world validation: docs/validation_protocol.md.
"""

import math
import sqlite3
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp import privacy  # noqa: E402
from ceapp.config import PROJECT_ROOT, load_config, merge  # noqa: E402
from ceapp.features import person_features  # noqa: E402
from ceapp.pipeline import run, synthetic_source  # noqa: E402
from ceapp.research import actions as f05  # noqa: E402
from ceapp.research import baseline as f06  # noqa: E402
from ceapp.research import changepoint as f10  # noqa: E402
from ceapp.research import sampling as f09  # noqa: E402
from ceapp.research import spatial as f07  # noqa: E402
from ceapp.research import synchrony as f03  # noqa: E402
from ceapp.research import uncertainty as f08  # noqa: E402
from ceapp.simulate import demo_setup  # noqa: E402

CFG = load_config()
RESULTS = []


def record(fid, name, metric, value, target, passed, note="", circular=False):
    if circular:
        note = ("CIRCULAR (simulator built from the method's own assumptions). " + note).strip()
    RESULTS.append((fid, name, metric, value, target, bool(passed), note))
    print(f"{'PASS' if passed else 'FAIL'}  {fid} {name}: {metric} = {value} (target {target}) {note}")


def sim_session(minutes, cameras=1, seed=7, extra=None, sim_kw=None, dense=False):
    """Run the full pipeline on the simulator; return (db connection, session id, sim)."""
    over, sim = demo_setup(minutes, cameras, seed, rows=10 if dense else 6, cols=9 if dense else 6,
                           occlusion_drop=0.9 if dense else 0.6)
    if sim_kw:
        for k, v in sim_kw.items():
            setattr(sim, k, v)
    db = Path(tempfile.mkdtemp()) / "v.db"
    over["storage"] = {"database": str(db)}
    over["privacy"] = dict(over.get("privacy", {}), retention_days=None)
    cfg = load_config(overrides=merge(over, extra or {}))
    sid = run(cfg, frames=synthetic_source(minutes, fps=cfg["sampling"]["max_fps"], cameras=cameras),
              source_kind="simulated", quiet=True, sim=sim)
    privacy.disable()
    return sqlite3.connect(db), sid, sim


def rows(con, sql, *args):
    return con.execute(sql, args).fetchall()


# --------------------------------------------------------------------- F1
def v01():
    con, sid, sim = sim_session(50, seed=11)
    got = dict(rows(con, "SELECT minute, phase FROM minutes WHERE session_id=? AND phase_source='inferred'", sid))
    truth = {m: sim.phase_at(m * 60 + 30) for m in got}
    pure = [m for m in got if sim.phase_at(m * 60) == sim.phase_at(m * 60 + 59)]  # skip boundary minutes
    acc = np.mean([got[m] == truth[m] for m in pure])
    record("F1", "Context / phase", "phase accuracy (non-boundary minutes)", f"{acc:.2f}", ">= 0.75", acc >= 0.75,
           f"n={len(pure)} minutes; real evaluation needs independent annotations (evaluate_phases.py)", circular=True)
    cons = rows(con, "SELECT phase, AVG(phase_consistent_pct) FROM minutes WHERE session_id=? GROUP BY phase", sid)
    record("F1", "Context / phase", "phase-consistent posture by phase", ", ".join(f"{p}: {v:.0f}%" for p, v in cons if v),
           "computed for each phase", True)


# --------------------------------------------------------------------- F2
def v02():
    errs = {}
    for cams in (1, 2):
        con, sid, sim = sim_session(6, cameras=cams, seed=5, dense=True)
        pm = [r[0] for r in rows(con, "SELECT people_mean FROM minutes WHERE session_id=?", sid)]
        errs[cams] = float(np.mean([abs(p - len(sim.students)) for p in pm]))
        n_true = len(sim.students)
        if cams == 2:
            mv = rows(con, "SELECT AVG(multi_view_pct), AVG(occlusion_pct) FROM minutes WHERE session_id=?", sid)[0]
    import validate_multicamera as VM
    r5 = VM.run_scenario(2, {"calib_noise_px": 5}, minutes=1, seed=3)
    record("F2", "Occlusion-aware fusion", "double counting with 5 px calibration error (count bias, people)",
           f"{r5['count_bias']:+.2f} (dup {r5['duplicates_per_100']:.2f}/100)", "|bias| < 1", abs(r5["count_bias"]) < 1,
           "36 students; was +7.0 with the earlier greedy 0.45 m matching")
    record("F2", "Occlusion-aware fusion", "count error 1 camera -> 2 cameras (people)",
           f"{errs[1]:.2f} -> {errs[2]:.2f}", "fused error < single-camera error", errs[2] < errs[1],
           f"{n_true} students in a dense room; seen by 2 cameras: {mv[0]:.0f}%")


# --------------------------------------------------------------------- F3
def v03():
    rng = np.random.default_rng(0)
    q_sync, q_ind = [], []
    for _ in range(50):
        base = (np.sin(np.linspace(0, 6, 120)) > 0).astype(float)
        q_sync.append(f03.variance_ratio(np.vstack([np.clip(base + rng.normal(0, 0.2, 120), 0, 1) for _ in range(20)])))
        q_ind.append(f03.variance_ratio(rng.random((20, 120))))
    record("F3", "Synchrony", "Q synchronous vs independent groups", f"{np.mean(q_sync):.2f} vs {np.mean(q_ind):.2f}",
           "> 0.6 vs < 0.1", np.mean(q_sync) > 0.6 and np.mean(q_ind) < 0.1)
    t = np.arange(0, 120, 0.5)
    errs = []
    for true_lag in (0, 2, 4, 6):
        f = np.sin(t / 6) + rng.normal(0, 0.1, len(t))
        b = np.sin((t - true_lag) / 6) + rng.normal(0, 0.1, len(t))
        errs.append(abs(f03.best_lag(f, b, 0.5, 10) - true_lag))
    record("F3", "Synchrony", "front-to-back lag error (s)", f"{max(errs):.1f}", "<= 1.0", max(errs) <= 1.0)
    hi, _, _ = sim_session(10, seed=3, sim_kw={"response_strength": 1.0})
    lo, _, _ = sim_session(10, seed=3, sim_kw={"response_strength": 0.0})
    qh = rows(hi, "SELECT AVG(sync_head_q) FROM minutes")[0][0]
    ql = rows(lo, "SELECT AVG(sync_head_q) FROM minutes")[0][0]
    record("F3", "Synchrony", "pipeline Q with vs without collective responses", f"{qh:.3f} vs {ql:.3f}",
           "with > without", qh > ql)


# --------------------------------------------------------------------- F4
def v04():
    # teacher.consent: true, as in a pilot where the teacher agreed (without consent no
    # teacher behaviour is analysed at all, so there would be nothing to check)
    con, sid, sim = sim_session(50, seed=21, extra={"teacher": {"consent": True}})
    r = {(e, i): (d, p) for e, i, d, p in rows(con, "SELECT event_type, indicator, delta, p_value FROM response_events "
                                                    "WHERE session_id=?", sid)}
    d, p = r.get(("slide_change", "head_up"), (None, None))
    ok = d is not None and d > 0 and p is not None and p < 0.05
    record("F4", "Teacher-student response", "head-up change after slide changes (simulated true effect)",
           f"+{d:.1f} pts, p={p:.3f}" if d is not None else "n/a", "> 0 and p < 0.05", ok)
    d2, p2 = r.get(("teacher_gesture", "head_up"), (None, None))
    ok2 = p2 is not None and p2 >= 0.05   # "n/a" (not computed) is a FAIL, not a pass
    record("F4", "Teacher-student response", "after teacher gestures (simulated NO effect)",
           f"{d2:+.1f} pts, p={p2:.3f}" if d2 is not None else "n/a", "p >= 0.05 (no false finding)", ok2)
    # skeleton event times are never stored (privacy rule R6); the per-minute count is (with consent)
    det = rows(con, "SELECT SUM(teacher_gesture_events) FROM minutes WHERE session_id=?", sid)[0][0] or 0
    record("F4", "Teacher-student response", "teacher gestures detected from skeleton vs simulated",
           f"{det} / {len(sim.teacher_events)}", "within 20%",
           abs(det - len(sim.teacher_events)) <= 0.2 * max(len(sim.teacher_events), 1))


# --------------------------------------------------------------------- F5
def _p(**kw):
    sys.path.insert(0, str(PROJECT_ROOT / "tests"))
    from helpers import person
    return person(**kw)


def v05():
    rng = np.random.default_rng(5)
    labels = ["hand_raise", "stretch", "stand_up", "writing", "turn_to_peer", "none"]
    conf = {a: {b: 0 for b in labels} for a in labels}
    for true in labels:
        for _ in range(60):
            fps = rng.choice([3, 5, 8])
            jit = lambda: rng.normal(0, 2.5)
            def frame(t, true=true):
                if true == "hand_raise":
                    p = _p(hand=True)
                elif true == "stretch":
                    p = _p(both_hands=True)
                elif true == "stand_up":
                    p = _p(y=400 - (110 if t > 1.2 else 0))
                elif true == "writing":
                    p = _p(pitch=0.1)
                    p.keypoints[10] = p.keypoints[10] + [10 * math.sin(2 * math.pi * 0.8 * t), 0]
                elif true == "turn_to_peer":
                    p = _p(yaw=0.45)
                else:
                    p = _p(pitch=rng.choice([0.1, 0.75]) if t == 0 else 0.75)
                p.keypoints = p.keypoints + np.array([[jit(), jit()] for _ in range(17)])
                return p
            win = [(i / fps, frame(i / fps)) for i in range(int(3 * fps) + 1)]
            act = f05.classify_window(win, CFG)
            pred = next((a for a in labels[:-1] if act[a]), "none")
            conf[true][pred] += 1
    acc = sum(conf[a][a] for a in labels) / sum(sum(v.values()) for v in conf.values())
    worst = min(labels, key=lambda a: conf[a][a])
    record("F5", "Temporal actions", "accuracy on 6 classes (noisy, 3-8 fps)", f"{acc:.2f}", ">= 0.90", acc >= 0.90,
           f"weakest: {worst} {conf[worst][worst]}/60; stretch->hand_raise confusions: {conf['stretch']['hand_raise']}",
           circular=True)


def v05_pipeline():
    """Whole pipeline (tracking + recognition) against the simulator's true action starts."""
    for cams in (1, 2):
        over, sim = demo_setup(45, cams, 7)
        db = Path(tempfile.mkdtemp()) / "a.db"
        over["storage"] = {"database": str(db)}
        cfg = load_config(overrides=over)
        truth = {"stand": 0, "hand": 0}
        orig = sim._step

        def step(t, dt, orig=orig, sim=sim, truth=truth):
            before = [(s.stand_until, s.hand_until) for s in sim.students]
            orig(t, dt)
            for (bs, bh), s in zip(before, sim.students):
                truth["stand"] += s.stand_until != bs and s.stand_until >= t
                truth["hand"] += s.hand_until != bh and s.hand_until >= t
        sim._step = step
        run(cfg, frames=synthetic_source(45, fps=cfg["sampling"]["max_fps"], cameras=cams), source_kind="simulated",
            quiet=True, sim=sim)
        privacy.disable()
        con = sqlite3.connect(db)
        st, hd = con.execute("SELECT SUM(act_stand_up), SUM(act_hand_raise) FROM minutes").fetchone()
        ok = abs(st - truth["stand"]) <= max(1, 0.2 * truth["stand"]) and abs(hd - truth["hand"]) <= 0.2 * truth["hand"]
        record("F5", "Temporal actions", f"full pipeline, {cams} camera(s): stand-ups / hand raises detected vs true",
               f"{st}/{truth['stand']} and {hd}/{truth['hand']}", "within 20%", ok,
               "hand raises held 1.6-5 s; some are hidden by occlusion")


# --------------------------------------------------------------------- F6
def v06():
    rng = np.random.default_rng(6)
    errs = []
    for up, down in [(0.75, 0.12), (0.55, 0.05), (0.9, 0.3), (0.45, 0.0)]:
        vals = np.concatenate([rng.normal(down, 0.05, 500), rng.normal(up, 0.06, 700)])
        errs.append(abs(f06.otsu_threshold(vals, bounds=(-1, 2)) - (up + down) / 2))
    record("F6", "Adaptive baseline", "head threshold error vs ideal midpoint (4 camera geometries)",
           f"{max(errs):.3f}", "<= 0.08 shoulder-widths", max(errs) <= 0.08)
    hits = fa = 0
    for _ in range(200):
        b = f06.EWMABaseline(0.2)
        zs = [b.update(x) for x in rng.normal(70, 3, 20)]
        fa += any(z is not None and abs(z) > 3 for z in zs)
        hits += (b.update(55) or 0) < -3
    record("F6", "Adaptive baseline", "15-pt drop flagged (z<-3) / false flags per 20 min",
           f"{hits/200:.2f} / {fa/200:.2f}", ">= 0.9 / <= 0.25", hits / 200 >= 0.9 and fa / 200 <= 0.25)


# --------------------------------------------------------------------- F7
def v07():
    ok = (f07.gini([1, 1, 1, 1, 1, 1]) == 0 and abs(f07.gini([0, 0, 0, 0, 0, 6]) - 5 / 6) < 1e-9)
    record("F7", "Spatial inequality", "Gini on known distributions", "0.00 and 0.83", "exact", ok)
    cfg = merge(CFG, {"spatial": {"rows": 3, "cols": 2, "window_minutes": 1}})
    sc = f07.SpatialCollector(cfg)
    rng = np.random.default_rng(7)
    true_up = {0: 0.85, 1: 0.70, 2: 0.55}
    for k in range(120):
        st = []
        for r in range(3):
            for i in range(14):
                st.append({"x_norm": (i + 0.5) / 14, "y_norm": 0.85 - 0.3 * r, "movement": 0.1,
                           "p_head_up": float(rng.random() < true_up[r]), "hand_onset": 0})
        sc.add_frame(k * 0.5, st)
    w = sc.flush()
    record("F7", "Spatial inequality", "front-to-back gradient (true -15 pts/row)", f"{w['front_back_gradient']:.1f}",
           "-15 +/- 4", abs(w["front_back_gradient"] + 15) <= 4)


# --------------------------------------------------------------------- F8
def v08():
    rng = np.random.default_rng(8)
    # Coverage of the ACTUAL per-minute estimator (person-clustered, fragmentation-corrected)
    # on simulated students with persistent, correlated frames (validate_uncertainty.py).
    import validate_uncertainty as VU
    truth = VU.population_truth(rng)
    cover = []
    for n, frag in ((8, 1), (15, 2), (30, 4)):
        hits = 0
        for _ in range(300):
            acc = VU.one_minute(rng, n, frag)
            _, lo, hi, _, _ = acc.cluster_interval()
            hits += lo <= truth <= hi
        cover.append(hits / 300)
    record("F8", "Uncertainty", "95% interval coverage, real estimator (N=8/15/30, id fragmentation 1/2/4)",
           ", ".join(f"{c:.2f}" for c in cover), "0.92-0.99", all(0.92 <= c <= 0.99 for c in cover),
           "sampling error only; pose misclassification not included")
    obs = list(rng.normal(0.32, 0.04, 60))
    thr = f08.personal_head_threshold(obs, 0.45, CFG)
    up_pitches = rng.normal(0.32, 0.04, 200)
    down_rate_global = float(np.mean(up_pitches < 0.45))
    down_rate_personal = float(np.mean(up_pitches < thr))
    record("F8", "Accessibility", "habitually-low-head student wrongly 'looking down' (global -> personal)",
           f"{down_rate_global:.2f} -> {down_rate_personal:.2f}", "personal < 0.10", down_rate_personal < 0.10)
    k, s = _p().keypoints, _p().scores.copy()
    s[[7, 8, 9, 10]] = 0.05
    record("F8", "Accessibility", "no measurable arm -> hand state", str(person_features(k, s, CFG).hand_raised),
           "None (unknown), not False", person_features(k, s, CFG).hand_raised is None)


# --------------------------------------------------------------------- F9
def v09():
    cfg = merge(CFG, {"source": {"process_fps": 2}, "sampling": {"latency_budget_ms": 400}})
    s, r = f09.AdaptiveSampler(cfg), f09.DynamicResolution(cfg)
    lat_hist = []
    scale, people = 1.0, 40
    for k in range(300):
        lat = 150 + 18 * people * scale * scale        # slow laptop model: ~870 ms at full size
        lat_hist.append(lat)
        s.update(lat, 0.5, 0.1)
        scale, _ = r.update([90] * people, lat)          # people big enough to shrink
    late = np.mean(lat_hist[-100:])
    record("F9", "Dynamic sampling/resolution", "latency on slow hardware: start -> settled (ms)",
           f"{lat_hist[0]:.0f} -> {late:.0f}", f"<= budget 400", late <= 400, f"scale {scale}, rate {s.fps:.2f} fps")
    s2 = f09.AdaptiveSampler(cfg)
    s2.update(30, 0.5, 0.1)
    s2.update(30, 0.85, 0.1)
    record("F9", "Dynamic sampling/resolution", "rate during a collective change (fast hardware)", f"{s2.fps:.0f} fps",
           "= max_fps 6", s2.fps == 6)
    rng = np.random.default_rng(9)
    correct = 0
    for _ in range(200):
        n = rng.integers(3, 12)
        truth = [(x, 100 + rng.integers(0, 400)) for x in rng.choice(np.arange(0, 1200, 100), n, replace=False)]
        boxes = []
        for x, y in truth:
            boxes.append([x, y, x + 80, y + 200, 0.9])
            if rng.random() < 0.5:   # duplicate from an overlapping tile
                boxes.append([x + rng.normal(0, 2), y + rng.normal(0, 2), x + 80, y + 200, 0.8])
            if rng.random() < 0.3:   # partial box at the tile edge
                boxes.append([x + 40, y, x + 80, y + 200, 0.5])
        correct += len(f09.nms(np.array(boxes, float), 0.5)) == n
    record("F9", "Dynamic sampling/resolution", "tile duplicate merging (exact person count)", f"{correct/200:.2f}",
           ">= 0.95", correct / 200 >= 0.95)


# --------------------------------------------------------------------- F10
def v10():
    rng = np.random.default_rng(10)
    found = loc = 0
    for _ in range(100):
        cp = rng.integers(60, 210)
        e = np.zeros(270)
        for i in range(1, 270):
            e[i] = 0.6 * e[i - 1] + rng.normal(0, 0.03)
        x = 0.7 + e
        x[cp:] -= 0.15
        ch = f10.detect_changes(list(range(270)), list(x), min_delta=0.08)
        hit = [c for c in ch if abs(c["t_s"] - cp) <= 3]
        found += bool(hit)
    fp = 0
    for _ in range(100):
        e = np.zeros(270)
        for i in range(1, 270):
            e[i] = 0.6 * e[i - 1] + rng.normal(0, 0.03)
        fp += len(f10.detect_changes(list(range(270)), list(0.7 + e), min_delta=0.08))
    record("F10", "Change points", "15-pt shift found within 30 s / false changes per lecture",
           f"{found/100:.2f} / {fp/100:.2f}", ">= 0.9 / <= 0.2", found / 100 >= 0.9 and fp / 100 <= 0.2,
           "autocorrelated noise, 45-min lectures")
    con, sid, sim = sim_session(16, seed=12)
    cps = [t for (t,) in rows(con, "SELECT t_s FROM change_points WHERE session_id=? AND indicator='head_up'", sid)]
    near = [t for t in cps if abs(t - 480) <= 60]
    record("F10", "Change points", "simulated lecture -> individual work at 480 s", f"{cps}",
           "a change within 60 s of 480", bool(near))


def write_report(path: Path, seconds: float):
    passed = sum(r[5] for r in RESULTS)
    lines = ["# Validation report: research features", "",
             f"Generated by `validate_research_features.py` on {time.strftime('%Y-%m-%d')} in {seconds:.0f} s. "
             f"**{passed}/{len(RESULTS)} checks passed.**", "",
             "**These are implementation checks on SIMULATED data, not real-world validation.** The simulator shares "
             "the methods' assumptions, so a pass shows the code does what it was designed to do. Rows marked "
             "CIRCULAR use data generated from the same signatures the method looks for. No indicator here is a "
             "measure of attention, engagement or learning. Real-video validation: docs/validation_protocol.md.", "",
             "| Feature | Check | Result | Target | Pass | Notes |", "|---|---|---|---|---|---|"]
    for fid, name, metric, value, target, ok, note in RESULTS:
        lines.append(f"| {fid} {name} | {metric} | {value} | {target} | {'yes' if ok else 'NO'} | {note} |")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    t0 = time.time()
    for fn in (v01, v02, v03, v04, v05, v05_pipeline, v06, v07, v08, v09, v10):
        try:
            fn()
        except Exception as e:  # each feature is validated independently
            record(fn.__name__.replace("v", "F"), "error", "exception", repr(e)[:80], "-", False)
    write_report(PROJECT_ROOT / "docs" / "validation_report.md", time.time() - t0)
    print(f"\n{sum(r[5] for r in RESULTS)}/{len(RESULTS)} passed. Report: docs/validation_report.md")
