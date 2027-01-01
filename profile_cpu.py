"""Time each step of the analysis on this computer's CPU (numbers only; nothing is saved).

    python profile_cpu.py                 # see: python profile_cpu.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp.perf import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
