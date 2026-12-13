"""Plumbing test of the EPFL-Laboratory evaluation (format parsing, convention search, fusion)."""
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import epfl_lab as el  # noqa: E402


def test_convention_search_and_perfect_fusion(tmp_path):
    root = tmp_path / "lab"; root.mkdir()
    Hs = []
    txt = "# header\n"
    for c in range(4):
        A = np.array([[1.2 + 0.1 * c, 0.3, -50.0 * c], [0.1, 2.0, 10.0], [0.0, 0.0005 * (c + 1), 1.0]])  # img -> cm
        Hs.append(A)
        txt += f"\n##########\n# Camera {c}\n##########\n\n# Ground plane homography\n" + \
               "\n".join("\t".join(f"{v:.6f}" for v in row) for row in A) + "\n\n# Head plane homography\n1 0 0\n0 1 0\n0 0 1\n"
    (root / "calibration-6p.txt").write_text(txt)
    rng = np.random.default_rng(0)
    nf, gw = 40, 56
    rows = [[int(rng.integers(5, 30)) + gw * int(rng.integers(5, 30)) for _ in range(6)] for _ in range(nf)]
    (root / "gt_lab_6p.txt").write_text("1\n" + f"{nf}\t6\t56\t56\t25\t0\t{nf}\n" + "\n".join("\t".join(map(str, r)) for r in rows) + "\n")
    recs = []
    for f, row in enumerate(rows):
        for c in range(4):
            ppl = []
            for v in row:
                xy = ((v % gw + 0.5) * 25, (v // gw + 0.5) * 25)
                u, w = el.apply_h(np.linalg.inv(Hs[c]), [xy])[0]
                ppl.append({"box": [u - 5, w - 30, u + 5, w], "foot": [u, w], "score": 0.9})
            recs.append({"frame": f, "cam": c, "latency_ms": 10.0, "people": ppl})
    cache = tmp_path / "cache"; cache.mkdir()
    (cache / "hardware.json").write_text("{}")
    (cache / "detections_test.json").write_text(json.dumps({"preset": "test", "wall_s": 1, "resources": {}, "records": recs}))
    el.cmd_evaluate(types.SimpleNamespace(root=str(root), cache=str(cache), out=str(tmp_path / "out")))
    R = json.loads((tmp_path / "out" / "epfl_lab_results.json").read_text())
    assert R["gt_convention"]["median_residual_m"] < 0.01 and R["accuracy_reported"]
    P = R["presets"]["test"]
    assert P["fused_all_r0.5"]["recall"] == 1.0 and P["fused_all_r0.5"]["precision"] == 1.0
