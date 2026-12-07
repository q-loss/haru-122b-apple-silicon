#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build}"
JOBS="${JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || echo 8)}"

# Verify ggml submodule is present (GitHub "Download ZIP" archives omit git submodules!)
if [ ! -f "$ROOT_DIR/ggml/CMakeLists.txt" ]; then
  if [ -d "$ROOT_DIR/.git" ]; then
    echo "[build-mac] ggml submodule missing — initializing automatically..."
    git -C "$ROOT_DIR" submodule update --init --recursive
  else
    echo "[ERROR] ggml/ submodule is missing (GitHub ZIP downloads do not include submodules)." >&2
    echo "        Please clone with --recursive instead:" >&2
    echo "        git clone --recursive https://github.com/q-loss/haru-122b-apple-silicon.git" >&2
    exit 1
  fi
fi

# Apply optional Metal NVFP4 patch to ggml submodule if present and not yet applied
PATCH="$ROOT_DIR/patches/ggml-metal-nvfp4.patch"
if [ -f "$PATCH" ] && [ -d "$ROOT_DIR/ggml/src/ggml-metal" ]; then
  if git -C "$ROOT_DIR/ggml" apply --check "$PATCH" 2>/dev/null; then
    echo "[build-mac] Applying patches/ggml-metal-nvfp4.patch to ggml..."
    git -C "$ROOT_DIR/ggml" apply "$PATCH"
  fi
fi

echo "[build-mac] Configuring Release Metal build in $BUILD_DIR..."
cmake -S "$ROOT_DIR" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_METAL=ON

echo "[build-mac] Building speech-cli with $JOBS threads..."
cmake --build "$BUILD_DIR" --target speech-cli -j "$JOBS"

echo "[build-mac] Done: $BUILD_DIR/speech"
