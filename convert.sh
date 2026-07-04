#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

if [ ! -x ".venv/bin/python" ]; then
    echo "[setup] Creating virtual environment..."
    python3 -m venv .venv
fi

# Install dependencies if they're missing (covers a fresh or half-built venv).
if ! ".venv/bin/python" -c "import ultralytics, onnxruntime" >/dev/null 2>&1; then
    echo "[setup] Installing dependencies (first run only - may take a few minutes and a few GB)..."
    ".venv/bin/python" -m pip install --upgrade pip
    ".venv/bin/python" -m pip install -r requirements.txt
fi

exec ".venv/bin/python" src/yolo2onnx.py "$@"
