"""One command to start a live class: checks cameras, config and models, then starts the session.

    python run_class.py --camera 0            # see: python run_class.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp.classrun import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
