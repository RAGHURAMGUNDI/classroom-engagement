"""Feature 1: audio activity, A/V sync, multimodal fusion, fallback, privacy (simulated / synthetic only)."""

import numpy as np
import pytest

from ceapp.audio.activity import AudioActivity, turn_taking
from ceapp.audio.simaudio import synth
from ceapp.audio.sync import AVClock, clap_onsets, estimate_offset_drift, from_events
from ceapp.audio.vad import FRAME_S, EnergyVAD, run_vad
from ceapp.config import load_config
from ceapp.research import multimodal as mm


def test_energy_vad_on_synthetic_speech():
    rng = np.random.default_rng(0)
    truth = []
    for k in range(30):
        truth += [bool(k % 2)] * int(rng.integers(15, 60))
    x = synth(truth, rng, -30, -50)
    p = np.array([r[0] for r in run_vad(EnergyVAD(), x)]) >= 0.5
    t = np.array(truth[:len(p)])
    assert (p & t).sum() / p.sum() > 0.8 and (p & t).sum() / t.sum() > 0.9


def test_webrtc_vad_runs_if_installed():
    pytest.importorskip("webrtcvad")
    from ceapp.audio.vad import WebRTCVAD
    rng = np.random.default_rng(1)
    x = synth([True] * 40 + [False] * 40, rng, -25, -60)
    res = run_vad(WebRTCVAD(2), x)
    assert len(res) == 80 and np.mean([r[0] for r in res[:40]]) > np.mean([r[0] for r in res[40:]])


def test_turn_taking_counts_party_changes_and_bridges_gaps():
    dt = FRAME_S
    seq = lambda s: np.repeat(np.array(s, bool), int(round(1 / dt)))   # one entry per second
    I = seq([1, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 1])
    C = seq([0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 0])
    n, ti, tc = turn_taking(I, C, dt, gap_s=1.5, min_turn_s=1.0)
    assert n == 2                         # I -> C -> I (the 1 s pause inside the first I turn is bridged)
    assert len(ti) == 2 and ti[0] == pytest.approx(6, abs=0.2) and tc[0] == pytest.approx(3, abs=0.2)


def test_class_speech_excludes_instructor_leakage():
    cfg = load_config()
    act = AudioActivity(cfg)
    rng = np.random.default_rng(2)
    for i in range(int(60 / FRAME_S)):
        t = i * FRAME_S
        inst_on = (t % 20) < 15
        stud_on = 55.2 <= t < 59.8           # a student answers in the pause after the instructor
        inst = (0.95, -24 + rng.normal(0, 1)) if inst_on else (0.05, -60)
        room_l = 10 * np.log10(10 ** (-55 / 10) + (10 ** (-44 / 10) if inst_on else 0) + (10 ** (-30 / 10) if stud_on else 0))
        room = (0.9 if (inst_on or stud_on) else 0.05, room_l)
        act.add(t, inst, room)
    out = act.flush()
    assert 70 <= out["audio_instructor_pct"] <= 80
    assert out["audio_class_pct"] < 12           # leakage of the instructor's voice is not "class speech"
    assert out["audio_turns"] >= 1


def test_av_sync_from_events_and_automatic():
    clk = from_events([10.0, 2710.0], [11.3, 2711.62])
    assert clk.a == pytest.approx(11.3 - 10.0 * clk.b, abs=1e-6) and clk.drift_ppm == pytest.approx(118.5, abs=1)
    dt = 0.5
    rng = np.random.default_rng(3)
    n = int(2700 / dt)
    drive = np.convolve(rng.normal(0, 1, n + 200), np.ones(8) / 8, mode="same")
    true = AVClock(1.5, 1 + 200e-6)
    t = np.arange(n) * dt
    audio = drive[100:100 + n]
    video = np.interp(t, true.to_video(t), audio) + rng.normal(0, 0.05, n)     # video sees the same driver
    res = estimate_offset_drift(audio, video, dt)
    est = res["clock"]
    assert res["reliable"] and abs(est.to_video(2000) - true.to_video(2000)) < 0.6


def test_clap_detection_ignores_quiet_jumps():
    lv = [-55.0] * 100
    lv[30] = -33.0      # speech onset: 22 dB jump but quiet
    lv[70] = -6.0       # clap
    assert clap_onsets(lv, FRAME_S) == [pytest.approx(70 * FRAME_S)]


def test_fusion_falls_back_to_vision_when_audio_missing():
    fus = mm.MultimodalPhaseFusion()
    row = {"head_up_pct": 30, "looking_down_pct": 70, "facing_front_pct": 45, "movement": 0.05,
           "behaviour_people": 30, "unknown_pct": 5}
    r_v = fus.minute(dict(row, audio_available=0))
    assert r_v["modalities"] == "V" and r_v["w_audio"] == 0 and r_v["disagreement"] is None
    only_v = mm.MultimodalPhaseFusion(use="V").minute(row)
    assert np.allclose(r_v["probs"], only_v["probs"])
    assert mm.PHASES[int(np.argmax(r_v["probs"]))] == "individual_work"


def test_fusion_flags_disagreement():
    fus = mm.MultimodalPhaseFusion()
    row = {"head_up_pct": 30, "looking_down_pct": 70, "facing_front_pct": 45, "movement": 0.05,
           "behaviour_people": 30, "unknown_pct": 0, "audio_available": 1, "audio_snr_db": 25,
           "audio_instructor_pct": 8, "audio_class_pct": 90, "audio_overlap_pct": 5, "audio_silence_pct": 5,
           "audio_turns": 2, "audio_rel_activity_db": 16}
    r = fus.minute(row)
    assert r["modalities"] == "VA" and r["disagreement"] > 0.5 and r["conflict"]
    assert 0 <= r["entropy"] <= 1


def test_low_quality_audio_gets_low_weight():
    assert mm.audio_weight({"audio_available": 1, "audio_snr_db": 4}) == 0
    assert mm.audio_weight({"audio_available": 1, "audio_snr_db": 25}) == pytest.approx(1)
    assert mm.audio_weight({"audio_available": 0, "audio_snr_db": 25}) == 0


def test_smoothing_removes_isolated_flips():
    fus = mm.MultimodalPhaseFusion(stay=0.9)
    lec = np.array([0.7, 0.1, 0.1, 0.05, 0.05])
    flip = np.array([0.3, 0.45, 0.1, 0.1, 0.05])
    out = fus.smooth([lec, lec, flip, lec, lec])
    assert int(np.argmax(out[2])) == 0


def test_fit_recovers_phase_means():
    rows, labels = [], []
    rng = np.random.default_rng(4)
    for c in mm.PHASES:
        for _ in range(40):
            rows.append({"audio_class_pct": rng.normal(10 * (1 + mm.PHASES.index(c)), 2)})
            labels.append(c)
    g = mm.GaussianPhaseModel(["audio_class_pct"]).fit(rows, labels)
    assert g.params["qa"]["audio_class_pct"][0] == pytest.approx(40, abs=2)


def test_audio_off_by_default_and_needs_approval():
    from ceapp.audio.feed import open_audio
    cfg = load_config()
    assert open_audio(cfg) is None
    cfg["audio"]["enabled"] = True
    assert open_audio(cfg) is None                          # not approved
    from ceapp.config import validate_config
    assert any("approval" in p for p in validate_config(cfg))


def test_instructor_channel_needs_teacher_consent():
    from ceapp.audio.feed import open_audio
    from ceapp.simulate import demo_setup
    from ceapp.audio.simaudio import SimAudio
    _, sim = demo_setup(2, 1, 1)
    cfg = load_config(overrides={"audio": {"enabled": True, "approved": True}})
    sa = SimAudio(sim)
    feed = open_audio(cfg, sim_audio=sa)
    assert sa.channels == ("classroom",)                    # instructor dropped without consent
    frames = feed.pull_until(5.0)
    assert frames and all(inst is None for _, inst, _ in frames)


def test_pipeline_with_audio_stores_no_audio_and_respects_small_groups(tmp_path):
    import sqlite3
    from ceapp import disclosure, privacy
    from ceapp.audio.simaudio import SimAudio
    from ceapp.pipeline import run, synthetic_source
    from ceapp.simulate import demo_setup
    for rows_, cols_ in ((6, 6), (2, 2)):
        over, sim = demo_setup(4, 1, 5, rows=rows_, cols=cols_)
        db = tmp_path / f"a{rows_}.db"
        over["storage"] = {"database": str(db)}
        over["privacy"] = dict(over["privacy"], retention_days=None)
        over["audio"] = {"enabled": True, "approved": True}
        over["teacher"] = dict(over["teacher"], consent=True)
        cfg = load_config(overrides=over)
        run(cfg, frames=synthetic_source(4, fps=cfg["sampling"]["max_fps"]), source_kind="simulated", quiet=True,
            sim=sim, sim_audio=SimAudio(sim, seed=1))
        privacy.disable()
        con = sqlite3.connect(db)
        assert disclosure.audit_database(con, 5) == []
        n_audio = con.execute("SELECT COUNT(*) FROM minutes WHERE audio_class_pct IS NOT NULL").fetchone()[0]
        if rows_ == 2:      # 4 students: no audio behaviour stored either
            assert n_audio == 0
        else:
            assert n_audio > 0
            assert con.execute("SELECT COUNT(*) FROM minutes WHERE audio_available=1").fetchone()[0] > 0
        blob = db.read_bytes()
        assert b"RIFF" not in blob and b"WAVE" not in blob          # no audio written
