"""Regenerate docs/indicators.md from src/ceapp/indicators.py (single source of truth)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from ceapp.indicators import INDICATORS, QUALITY  # noqa: E402

lines = ["# Indicator definitions", "",
         "Generated from `src/ceapp/indicators.py` by `python tools_gen_indicators.py`. Do not edit by hand.", "",
         "Every indicator describes **observable body pose of the class as a group**. None of them measures attention,",
         "engagement, interest, understanding or learning. Kinds:", "",
         "- **measurement**: a fixed geometric rule on body keypoints (still subject to pose-model errors);",
         "- **derived**: a statistic of measurements (change vs baseline, co-variation);",
         "- **inferred**: depends on an interpretation step (an inferred teaching phase, or an activity recognised",
         "  from a pattern); a hypothesis until checked against independent human observers.", "",
         "| Column | Label | Kind | Unit |", "|---|---|---|---|"]
for k, d in INDICATORS.items():
    lines.append(f"| `{k}` | {d['label']} | {d['kind']} | {d['unit']} |")
lines.append("")
for k, d in INDICATORS.items():
    lines += [f"## {d['label']} (`{k}`, {d['kind']})", "", f"**Unit:** {d['unit']}", "",
              f"**How it is calculated:** {d['how']}", "", f"**What it does NOT mean:** {d['not']}", ""]
lines += ["## Data-quality columns", ""] + [f"- `{k}`: {v}" for k, v in QUALITY.items()]
lines += ["", "Thresholds are in `config.yaml` under `features`. They are starting guesses and must be calibrated",
          "against approved footage and human observer ratings.", ""]
(ROOT / "docs" / "indicators.md").write_text("\n".join(lines))
print("wrote docs/indicators.md")
