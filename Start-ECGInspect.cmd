@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Please install the project environment as described in README.md.
  pause
  exit /b 1
)
set OPENBLAS_NUM_THREADS=1
set PYTHONUTF8=1
echo ECGInspect   http://127.0.0.1:8765/
echo Leave this window open. Press Ctrl+C to stop the service.
".venv\Scripts\python.exe" server.py --open
if errorlevel 1 pause
