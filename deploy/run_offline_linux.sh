#!/usr/bin/env bash
# Run the processor in a Linux network namespace with NO network at all
# (only its own loopback). Works without root (user namespaces).
# Use for recorded video files. For IP cameras use the nftables method in
# docs/offline_deployment.md instead, which allows only the camera addresses.
#
#   deploy/run_offline_linux.sh --input data/lesson.mp4 --label "CH101 week 3"
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-.venv/bin/python}"
exec unshare --user --map-root-user --net -- bash -c '
  "$0" deploy/netns_lo_up.py >/dev/null 2>&1 || ip link set lo up 2>/dev/null || true
  # prove there is no route out before starting
  if "$0" -c "import socket; socket.create_connection((\"1.1.1.1\", 443), timeout=3)" 2>/dev/null; then
    echo "ERROR: internet is reachable inside the namespace, refusing to run." >&2; exit 2
  fi
  exec "$0" process_video.py "$@"
' "$PY" "$@"
