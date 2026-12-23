#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${ROOT}/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then
  PYTHON="python3"
fi

HOST="${1:-127.0.0.1}"
PORT="${2:-7860}"
shift $(( $# >= 2 ? 2 : $# ))

export PYTHONUTF8=1
echo "Starting Sinphony Paper Web UI at http://${HOST}:${PORT} ..."
exec "$PYTHON" "${ROOT}/app/sinphony_server.py" --host "$HOST" --port "$PORT" "$@"
