#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SPEECH="${HARU_SPEECH_BIN:-$ROOT_DIR/build/speech}"
PROFILE="${HARU_PROFILE:-$ROOT_DIR/.cache/ja_profile.hprf}"
PID_FILE="${HARU_PID_FILE:-$ROOT_DIR/.cache/haru-122b-server.pid}"
PORT="${HARU_PORT:-8998}"
HOST="${HARU_HOST:-127.0.0.1}"
MODEL_SPEC="${HARU_MODEL_SPEC:-haru-122b-preview:iq2_s}"

if [ ! -x "$SPEECH" ]; then
  echo "[Haru] Binary not found at $SPEECH — building first..."
  "$ROOT_DIR/scripts/build-mac.sh"
fi

mkdir -p "$(dirname "$PROFILE")" "$(dirname "$PID_FILE")"

# Resolve model path (either HARU_MODEL override or cached official speech.cpp pull)
if [ -n "${HARU_MODEL:-}" ]; then
  MODEL="$HARU_MODEL"
else
  echo "[Haru] Resolving model: $MODEL_SPEC (downloads once with SHA-256 verification)..."
  MODEL="$("$SPEECH" pull "$MODEL_SPEC" | tail -n 1)"
fi

if [ ! -f "$MODEL" ]; then
  echo "[ERROR] Model file not found: $MODEL" >&2
  exit 1
fi

stop_managed_server() {
  if [ -f "$PID_FILE" ]; then
    local old_pid cmd i
    old_pid="$(tr -dc '0-9' < "$PID_FILE" 2>/dev/null || true)"
    if [ -n "$old_pid" ] && [ "$old_pid" != "$$" ] && kill -0 "$old_pid" 2>/dev/null; then
      cmd="$(ps -p "$old_pid" -o comm= 2>/dev/null || true)"
      case "$cmd" in
        *speech*)
          echo "[Haru] Stopping previous server started by this repo (PID=${old_pid})..."
          kill -TERM "$old_pid" 2>/dev/null || true
          for i in $(seq 1 25); do
            kill -0 "$old_pid" 2>/dev/null || break
            sleep 0.2
          done
          if kill -0 "$old_pid" 2>/dev/null; then
            echo "[Haru] Force-killing unresponsive managed server (PID=${old_pid})..."
            kill -KILL "$old_pid" 2>/dev/null || true
            for i in $(seq 1 10); do
              kill -0 "$old_pid" 2>/dev/null || break
              sleep 0.2
            done
          fi
          echo "[Haru] Previous managed server stopped cleanly."
          ;;
      esac
    fi
    rm -f "$PID_FILE"
  fi

  # Never kill unrelated processes listening on $PORT (even another speech.cpp instance)
  local port_pids p cmd
  port_pids="$(lsof -ti "tcp:${PORT}" -sTCP:LISTEN 2>/dev/null || true)"
  if [ -n "$port_pids" ]; then
    for p in $port_pids; do
      cmd="$(ps -p "$p" -o comm= 2>/dev/null || true)"
      echo "[ERROR] Port ${PORT} is already in use by PID=${p} (${cmd:-unknown})." >&2
    done
    echo "        Stop that process first, or launch on another port: HARU_PORT=8999 $0" >&2
    exit 1
  fi
}

stop_managed_server

# Haru-Strata Metal Expert Arena tuning (optimal for Apple Silicon 64 GB Unified Memory)
export HARU_STREAM=1
export HARU_TURBO=1
export HARU_DENSE_QUANT="${HARU_DENSE_QUANT:-0}"
export HARU_COLD_TIER="${HARU_COLD_TIER:-0}"
export HARU_HOT_GB="${HARU_HOT_GB:-0}"
export HARU_MAX_SECONDS="${HARU_MAX_SECONDS:-600}"
export HARU_ARENA_GB="${HARU_ARENA_GB:-37}"
export HARU_PREWARM_BIAS=1
export HARU_PREWARM_PCT="${HARU_PREWARM_PCT:-98}"
export HARU_USER_NOISE_SCALE="${HARU_USER_NOISE_SCALE:-0.25}"
export HARU_TURBO_FALLBACK="${HARU_TURBO_FALLBACK:-0}"
export HARU_LOOKAHEAD_K="${HARU_LOOKAHEAD_K:-12}"
export HARU_TURBO_HEAL_WAIT_MS="${HARU_TURBO_HEAL_WAIT_MS:-25}"
export HARU_TURBO_HEAL_COV="${HARU_TURBO_HEAL_COV:-0.95}"
export HARU_TURBO_BG_MAX="${HARU_TURBO_BG_MAX:-64}"
export HARU_IO_THREADS="${HARU_IO_THREADS:-8}"
export HARU_STATS="${HARU_STATS:-1}"
export HARU_PROFILE_LOAD="$PROFILE"
export HARU_PROFILE_SAVE="$PROFILE"
export HARU_WEB_DIR="$ROOT_DIR/web"

echo "================================================================"
echo "  Haru-122B-A10B-Preview Live Call Web UI (Apple Silicon Metal)"
echo "  URL   : http://${HOST}:${PORT}/haru/"
echo "  Model : $(basename "$MODEL")"
echo "  Arena : ${HARU_ARENA_GB} GiB Metal Expert Arena (~99.9% weight cov)"
echo "================================================================"

# Record this process PID right before exec (exec preserves $$)
echo "$$" > "$PID_FILE"

exec "$SPEECH" serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --language "${HARU_LANG:-ja}" \
  --max-seconds "$HARU_MAX_SECONDS" \
  --no-warmup \
  "$@"
