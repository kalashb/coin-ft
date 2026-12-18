#!/usr/bin/env bash
# Runs a project script with the repo's .venv Python and serial-port (dialout) access,
# from any terminal, without activating anything first.
#
#   ./run.sh visualization/coinft_scale.py
#   ./run.sh visualization/coinft_axis_check.py --free
set -e
cd "$(dirname "$0")"

PY=.venv/bin/python
if [ ! -x "$PY" ]; then
    echo "No .venv found. Create it with: python3 -m venv .venv && .venv/bin/pip install -r requirements.txt" >&2
    exit 1
fi
if [ $# -eq 0 ]; then
    echo "Usage: ./run.sh <script.py> [args...]" >&2
    exit 1
fi

if id -nG | grep -qw dialout; then
    exec "$PY" "$@"
else
    # Group added but not active in this session yet (before re-login): run under it.
    exec sg dialout -c "$(printf '%q ' "$PY" "$@")"
fi
