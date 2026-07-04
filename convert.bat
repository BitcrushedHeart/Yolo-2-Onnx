@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating virtual environment...
    python -m venv .venv
    if errorlevel 1 (
        echo [error] Could not create a virtual environment. Is Python 3.9+ installed and on PATH?
        exit /b 1
    )
)

rem Install dependencies if they're missing (covers a fresh or half-built venv).
".venv\Scripts\python.exe" -c "import ultralytics, onnxruntime" 2>nul
if errorlevel 1 (
    echo [setup] Installing dependencies ^(first run only - may take a few minutes and a few GB^)...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [error] Dependency installation failed.
        exit /b 1
    )
)

".venv\Scripts\python.exe" src\yolo2onnx.py %*
