#!/usr/bin/env bash
# Start the complete Road Damage AI application (FastAPI backend + React interface) on one URL.
#   ./start.sh            -> http://localhost:8000
#   PORT=9000 ./start.sh  -> another port
# First run only: creates the Python environment and installs the frontend packages if they are missing.
set -euo pipefail
cd "$(dirname "$0")"
PORT="${PORT:-8000}"

if [ ! -x .venv/bin/python ]; then
  echo "==> Creating Python environment (.venv) - first run only"
  python3 -m venv .venv
  .venv/bin/pip install -q --upgrade pip
  .venv/bin/pip install -q -r requirements-lock.txt
  .venv/bin/pip install -q -e .
fi

# Final model + its calibration must be present (the app never falls back to fake predictions)
WEIGHTS=$(.venv/bin/python -c "import sys; sys.path.insert(0,'ml'); from roaddamage.config import load_config; print(load_config()['model']['default_weights'])")
[ -f "$WEIGHTS" ] || { echo "ERROR: model weights $WEIGHTS not found"; exit 1; }
[ -f "${WEIGHTS%.pt}.calibration.json" ] || echo "WARNING: no calibration file for $WEIGHTS - raw confidences will be shown"

# Build the web interface if it is missing or older than its sources
if [ ! -f frontend/dist/index.html ] || [ -n "$(find frontend/src frontend/index.html -newer frontend/dist/index.html 2>/dev/null | head -1)" ]; then
  echo "==> Building the web interface"
  command -v npm >/dev/null || { echo "ERROR: Node.js/npm is required to build the interface (https://nodejs.org)"; exit 1; }
  ( cd frontend && { [ -d node_modules ] || npm ci --silent; } && npm run build --silent )
fi

if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
  echo "ERROR: port $PORT is already in use. Stop the other process or run: PORT=8001 ./start.sh"; exit 1
fi

echo "==> Starting Road Damage AI on http://localhost:$PORT  (Ctrl+C to stop)"
echo "    model: $WEIGHTS"
exec .venv/bin/uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port "$PORT"
