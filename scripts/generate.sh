#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-python}"
DEVICE="${DEVICE:-cpu}"
exec "$PY" -m app.cli generate --device "$DEVICE" "$@"
