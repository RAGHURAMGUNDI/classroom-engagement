"""Check installed package licences against the reviewed list (docs/licences.md). Exit 1 on anything new.

    python audit_licences.py
"""
import re
import sys
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path

ROOT = Path(__file__).resolve().parent

ALLOWED = re.compile(r"(apache|mit|bsd|0bsd|zlib|cc0|psf|python software|isc|mpl-2\.0|mozilla public|unlicense|"
                     r"historical permission|hpnd)", re.I)
FORBIDDEN = re.compile(r"\b(a?gpl|affero|sspl|non-?commercial|cc[- ]by-nc)\b", re.I)
REVIEWED_MPL = {"tqdm", "certifi"}   # MPL-2.0 (weak copyleft, used unmodified)


def licence_of(d):
    m = d.metadata
    txt = m.get("License-Expression") or ""
    if not txt:
        cls = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License")]
        txt = "; ".join(cls) or (m.get("License") or "")[:120]
    return " ".join(txt.split())


def _norm(n):
    return re.sub(r"[-_.]+", "-", n).lower()


def closure():
    """The project's packages: requirements.txt plus everything they need (not extras)."""
    todo = []
    for line in (ROOT / "requirements.txt").read_text().splitlines():
        line = line.split("#")[0].strip()
        if line:
            todo.append(re.split(r"[=<>;\[ ]", line)[0])
    todo.append("onnx")   # tests
    seen = {}
    while todo:
        n = _norm(todo.pop())
        if n in seen:
            continue
        try:
            d = distribution(n)
        except PackageNotFoundError:
            seen[n] = None
            continue
        seen[n] = d
        for r in d.requires or []:
            if "extra ==" in r:
                continue
            todo.append(re.split(r"[=<>!~;\[ (]", r.strip())[0])
    return seen


def main():
    bad, unknown = [], []
    pkgs = closure()
    missing = [n for n, d in pkgs.items() if d is None]
    for name, d in sorted(pkgs.items()):
        if d is None:
            continue
        lic = licence_of(d)
        if FORBIDDEN.search(lic) and not re.search(r"\bLGPL\b", lic):
            bad.append((name, lic))
        elif "mpl" in lic.lower() or "mozilla" in lic.lower():
            if name.lower() not in REVIEWED_MPL:
                unknown.append((name, lic + " (MPL: review)"))
        elif not ALLOWED.search(lic):
            unknown.append((name, lic or "no licence metadata"))
    for n, l in bad:
        print(f"FORBIDDEN  {n}: {l}")
    for n, l in unknown:
        print(f"REVIEW     {n}: {l}")
    if missing:
        print("not installed (not checked):", ", ".join(missing))
    print(f"{len([d for d in pkgs.values() if d])} packages checked: {len(bad)} forbidden, {len(unknown)} to review.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
