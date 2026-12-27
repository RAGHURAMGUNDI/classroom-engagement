#!/usr/bin/env bash
# One-time setup on a Mac (or Linux). Run from the project folder:  ./setup_mac.sh
set -e
cd "$(dirname "$0")"

echo "== Checking your computer =="
echo "Chip: $(uname -m)   (arm64 = Apple Silicon, x86_64 = Intel)"

# The Mac's built-in Python 3.9 is too old. Look for 3.12 or 3.13 (3.11 is too old for numpy 2.5).
PY=""
for c in python3.12 python3.13 /opt/homebrew/bin/python3.12 /opt/homebrew/bin/python3.13 /usr/local/bin/python3.12 /usr/local/bin/python3.13; do
  if command -v "$c" >/dev/null 2>&1; then PY="$c"; break; fi
done
if [ -z "$PY" ]; then
  echo
  echo "Python 3.12 or 3.13 was not found."
  echo "Install it from https://www.python.org/downloads/macos/ (choose 3.12),"
  echo "or with Homebrew:  brew install python@3.12"
  echo "Then run ./setup_mac.sh again."
  exit 1
fi
echo "Using $($PY --version) at $(command -v $PY)"

echo
echo "== Creating a private Python environment in .venv =="
"$PY" -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip -q
pip install -r requirements.txt
pip install -e . --no-deps -q       # adds the run-class command

echo
echo "== Downloading the pose model (only step that needs internet) =="
python download_models.py

echo
echo "== Running the tests =="
python -m pytest -q

echo
echo "Setup complete. Next:"
echo "  source .venv/bin/activate"
echo "  ./run_class.sh --check-only --camera 0   # check webcam, config and model"
echo "  ./run_class.sh --camera 0                # start a live class (Ctrl+C to end)"
echo "  python process_video.py --demo          # simulated class, to try the dashboard"
echo "  ./run_dashboard.sh                      # opens http://127.0.0.1:8501"
