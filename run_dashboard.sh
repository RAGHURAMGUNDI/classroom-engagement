#!/usr/bin/env bash
# Start the dashboard on this computer only (http://127.0.0.1:8501).
cd "$(dirname "$0")"
[ -d .venv ] && source .venv/bin/activate
echo "Dashboard: http://127.0.0.1:8501   (only reachable from this computer; Ctrl+C to stop)"
streamlit run dashboard/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
