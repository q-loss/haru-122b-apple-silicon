#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SPEECH="${HARU_SPEECH_BIN:-$ROOT_DIR/build/speech}"
PROFILE="${HARU_PROFILE:-$ROOT_DIR/.cache/ja_profile.hprf}"
PORT="${HARU_PORT:-8998}"
HOST="${HARU_HOST:-127.0.0.1}"
MODEL_SPEC="${HARU_MODEL_SPEC:-haru-122b-preview:iq2_s}"

if [ ! -x "$SPEECH" ]; then
  echo "[Haru] Binary not found at $SPEECH — building first..."
  "$ROOT_DIR/scripts/build-mac.sh"
fi

mkdir -p "$(dirname "$PROFILE")"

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

stop_existing_servers() {
  local pids=""
  local p cmd

  # 1. Stop any running speech serve process to prevent 2x Unified Memory collision
  for p in $(pgrep -f "speech serve" 2>/dev/null || true); do
    [ "$p" = "$$" ] && continue
    cmd="$(ps -p "$p" -o comm= 2>/dev/null || true)"
    case "$cmd" in
      *speech*) pids="$pids $p" ;;
    esac
  done

  # 2. Check anything listening on $PORT
  for p in $(lsof -ti "tcp:${PORT}" -sTCP:LISTEN 2>/dev/null || true); do
    [ "$p" = "$$" ] && continue
    cmd="$(ps -p "$p" -o comm= 2>/dev/null || true)"
    case "$cmd" in
      *speech*)
        pids="$pids $p"
        ;;
      *)
        echo "[ERROR] Port ${PORT} is in use by non-Haru process: PID=${p} (${cmd:-unknown})" >&2
        echo "        Stop it manually or run with HARU_PORT=8999 $0" >&2
        exit 1
        ;;
    esac
  done

  local unique_pids=""
  for p in $pids; do
    case " $unique_pids " in
      *" $p "*) ;;
      *) unique_pids="$unique_pids $p" ;;
    esac
  done
  unique_pids="${unique_pids# }"

  if [ -z "$unique_pids" ]; then
    return 0
  fi

  echo "[Haru] Stopping existing server process(es): ${unique_pids}"
  kill -TERM $unique_pids 2>/dev/null || true

  local i alive=""
  for i in $(seq 1 25); do
    alive=""
    for p in $unique_pids; do
      if kill -0 "$p" 2>/dev/null; then
        alive="$alive $p"
      fi
    done
    [ -z "$alive" ] && break
    sleep 0.2
  done

  if [ -n "$alive" ]; then
    echo "[Haru] Force-killing stubborn process(es):${alive}"
    kill -KILL $alive 2>/dev/null || true
    for i in $(seq 1 10); do
      local still=""
      for p in $alive; do
        if kill -0 "$p" 2>/dev/null; then
          still="$still $p"
        fi
      done
      [ -z "$still" ] && break
      sleep 0.2
    done
  fi
  echo "[Haru] Previous server stopped cleanly."
}

stop_existing_servers

# Haru-Strata Metal Expert Arena tuning (optimal for Apple Silicon 64 GB Unified Memory)
export HARU_STREAM=1
export HARU_TURBO=1
export HARU_DENSE_QUANT="${HARU_DENSE_QUANT:-0}"
export HARU_COLD_TIER="${HARU_COLD_TIER:-0}"
export HARU_HOT_GB="${HARU_HOT_GB:-0}"
export HARU_MAX_SECONDS="${HARU_MAX_SECONDS:-600}"
export HARU_ARENA_GB="${HARU_ARENA_GB:-36}"
export HARU_PREWARM_BIAS=1
export HARU_PREWARM_PCT="${HARU_PREWARM_PCT:-92}"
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

exec "$SPEECH" serve "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --language "${HARU_LANG:-ja}" \
  --max-seconds "$HARU_MAX_SECONDS" \
  --no-warmup \
  "$@"
