#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")" && pwd)"
PORT="${HARU_PORT:-8998}"
URL="http://127.0.0.1:${PORT}/haru/"

# Open browser automatically once the server finishes loading (~10s)
(
  for _ in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:${PORT}/speech/models" >/dev/null 2>&1; then
      open "$URL"
      exit 0
    fi
    sleep 0.5
  done
) &

exec "$ROOT_DIR/scripts/run-haru-122b-web.sh"
