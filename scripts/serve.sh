#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="python"
fi
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8766}"
DEVICE="${DEVICE:-cpu}"
exec "$PY" -m app.cli serve --host "$HOST" --port "$PORT" --device "$DEVICE"
