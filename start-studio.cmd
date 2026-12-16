@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo Install the Python environment first. See README.md.
    pause
    exit /b 1
)
echo Open http://127.0.0.1:8765/ once the server is ready. Press Ctrl+C to stop.
".venv\Scripts\python.exe" -m uvicorn app.main:create_app --factory --host 127.0.0.1 --port 8765
if errorlevel 1 pause
