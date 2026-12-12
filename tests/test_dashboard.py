"""The dashboard renders every tab without errors for vision-only and multimodal sessions (headless)."""

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytest.importorskip("streamlit")


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    from ceapp import privacy
    from ceapp.audio.simaudio import SimAudio
    from ceapp.config import load_config
    from ceapp.pipeline import run, synthetic_source
    from ceapp.simulate import demo_setup
    path = tmp_path_factory.mktemp("dash") / "d.db"
    for multimodal in (False, True):
        over, sim = demo_setup(8, 1, 21)
        over["storage"] = {"database": str(path)}
        over["privacy"] = dict(over["privacy"], retention_days=None)
        if multimodal:
            over["audio"] = {"enabled": True, "approved": True}
            over["teacher"] = dict(over["teacher"], consent=True)
            over["strategy"] = {"min_events": 2}
        cfg = load_config(overrides=over)
        run(cfg, frames=synthetic_source(8, fps=cfg["sampling"]["max_fps"]), source_kind="simulated", quiet=True,
            sim=sim, sim_audio=SimAudio(sim, seed=1) if multimodal else None)
        privacy.disable()
    return path


@pytest.mark.parametrize("which", [0, 1])
def test_dashboard_renders(db, which, monkeypatch):
    from streamlit.testing.v1 import AppTest
    monkeypatch.setenv("CEAPP_DB", str(db))
    monkeypatch.setenv("CEAPP_SESSION_INDEX", str(which))
    at = AppTest.from_file(str(ROOT / "dashboard" / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.message for e in at.exception]
    labels = [t.label for t in at.tabs]
    assert "Teaching Strategy Analytics" in labels and "Multimodal timeline" in labels
