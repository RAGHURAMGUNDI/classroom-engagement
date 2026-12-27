#!/usr/bin/env bash
# Start a live class session from the project folder:  ./run_class.sh --camera 0
# Uses the private Python environment (.venv) made by setup_mac.sh if it exists.
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
exec python run_class.py "$@"
