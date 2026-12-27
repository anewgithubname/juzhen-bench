#!/usr/bin/env bash
set -euo pipefail

# One-line launcher for juzhen-bench on macOS & Linux.
# Auto-detects Apple Silicon (Metal), NVIDIA GPU (CUDA 12), or CPU,
# creates an isolated cached virtualenv, installs dependencies, and runs the benchmark.
#
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash
#   curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --device cpu
#   curl -fsSL https://raw.githubusercontent.com/anewgithubname/juzhen-bench/main/scripts/bench.sh | bash -s -- --verbose

BENCH_SRC="${JUZHEN_BENCH_SRC:-https://github.com/anewgithubname/juzhen-bench/archive/refs/heads/main.zip}"
CACHE_ROOT="${XDG_CACHE_HOME:-$HOME/.cache}/juzhen-bench"

# Pick python3
if command -v python3 >/dev/null 2>&1; then
    PYTHON=python3
elif command -v python >/dev/null 2>&1; then
    PYTHON=python
else
    echo "Error: python3 is required (Python 3.9+)." >&2
    exit 1
fi

# Check whether user explicitly passed --device cpu or --device gpu
REQ_DEVICE="auto"
ARGS=("$@")
for ((i=0; i<${#ARGS[@]}; i++)); do
    case "${ARGS[$i]}" in
        --device=*)
            REQ_DEVICE="${ARGS[$i]#--device=}"
            ;;
        --device)
            if (( i + 1 < ${#ARGS[@]} )); then
                REQ_DEVICE="${ARGS[$((i+1))]}"
            fi
            ;;
    esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
HAS_NVIDIA=0
if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
    HAS_NVIDIA=1
fi

if [[ "$REQ_DEVICE" == "cpu" ]]; then
    JZ_PKG="pyjuzhen"
    TARGET_DEVICE="cpu"
elif [[ "$OS" == "Darwin" && "$ARCH" == "arm64" ]]; then
    JZ_PKG="pyjuzhen"
    TARGET_DEVICE="gpu"
elif [[ "$HAS_NVIDIA" -eq 1 ]]; then
    JZ_PKG="pyjuzhen-cu12"
    TARGET_DEVICE="gpu"
elif [[ "$REQ_DEVICE" == "gpu" ]]; then
    echo "Error: --device gpu requested, but neither NVIDIA GPU nor Apple Silicon was detected." >&2
    exit 1
else
    JZ_PKG="pyjuzhen"
    TARGET_DEVICE="cpu"
fi

VENV_DIR="$CACHE_ROOT/venv-$JZ_PKG"
if [[ ! -x "$VENV_DIR/bin/python" ]]; then
    echo "[juzhen-bench] Creating isolated environment in $VENV_DIR ..." >&2
    mkdir -p "$CACHE_ROOT"
    "$PYTHON" -m venv "$VENV_DIR"
fi

VENV_PIP="$VENV_DIR/bin/pip"
VENV_BIN="$VENV_DIR/bin/juzhen-bench"

# Install Juzhen wheel if missing
if ! "$VENV_DIR/bin/python" -c "import juzhen" >/dev/null 2>&1; then
    echo "[juzhen-bench] Installing $JZ_PKG ..." >&2
    "$VENV_PIP" install -q -U pip >/dev/null 2>&1 || true
    "$VENV_PIP" install -q -U "$JZ_PKG"
fi

# Install or refresh juzhen-bench CLI
if [[ ! -x "$VENV_BIN" || "${JUZHEN_BENCH_UPDATE:-0}" == "1" ]]; then
    echo "[juzhen-bench] Installing juzhen-bench ..." >&2
    "$VENV_PIP" install -q -U "$BENCH_SRC"
fi

# Forward user args; add --device if user did not pass one
if [[ "$REQ_DEVICE" == "auto" ]]; then
    exec "$VENV_BIN" --device "$TARGET_DEVICE" "$@"
else
    exec "$VENV_BIN" "$@"
fi
