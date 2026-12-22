#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8766}"
DEVICE="${DEVICE:-cpu}"
exec "$PY" -m app.cli serve --host "$HOST" --port "$PORT" --device "$DEVICE"
