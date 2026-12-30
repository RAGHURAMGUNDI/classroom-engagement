"""Watch each camera for a few seconds and report frame rate, pauses, darkness and frozen pictures.

    python check_cameras.py --camera 0 --seconds 10     # see: python check_cameras.py --help
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from ceapp.camcheck import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
