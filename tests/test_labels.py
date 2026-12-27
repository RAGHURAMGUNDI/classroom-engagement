"""Issue 7: labels describe observable pose, and docs stay in sync with the code."""

import subprocess
import sys
from pathlib import Path

from ceapp.indicators import INDICATORS

ROOT = Path(__file__).resolve().parents[1]
MENTAL = ("attent", "engag", "interest", "focus", "understand", "learn", "bored", "distract", "listen")


def test_labels_are_observable():
    for k, d in INDICATORS.items():
        low = d["label"].lower()
        assert not any(w in low for w in MENTAL), f"{k}: '{d['label']}' names a mental state"
        assert d["kind"] in ("measurement", "derived", "inferred")
        assert d["not"], f"{k} needs a 'what it does NOT mean' text"


def test_indicator_doc_is_generated_from_code(tmp_path):
    before = (ROOT / "docs" / "indicators.md").read_text()
    subprocess.run([sys.executable, str(ROOT / "tools_gen_indicators.py")], check=True, capture_output=True)
    assert (ROOT / "docs" / "indicators.md").read_text() == before, "run python tools_gen_indicators.py"
