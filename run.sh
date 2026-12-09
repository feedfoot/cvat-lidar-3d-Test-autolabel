#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

VENV_DIR="$ROOT_DIR/.venv"
SYS_PY="/Library/Frameworks/Python.framework/Versions/3.13/bin/python3"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    if [ -x "$SYS_PY" ]; then
        "$SYS_PY" -m venv --system-site-packages "$VENV_DIR"
    else
        python3 -m venv --system-site-packages "$VENV_DIR"
    fi
fi

mkdir -p "$ROOT_DIR/workspaces"

export PYTORCH_ENABLE_MPS_FALLBACK=1

if [ "$#" -eq 0 ]; then
    exec "$VENV_DIR/bin/python" -m app.main serve --host 127.0.0.1 --port 8766
else
    exec "$VENV_DIR/bin/python" -m app.main "$@"
fi
