@echo off
setlocal
title AI Workout Monitor - Live

cd /d "%~dp0"

if not exist "live_monitor.py" (
    echo ERROR: live_monitor.py was not found in this folder.
    echo.
    pause
    exit /b 1
)

if exist ".venv\Scripts\pythonw.exe" (
    start "" ".venv\Scripts\pythonw.exe" "live_monitor.py"
    exit /b 0
)

if exist ".venv\Scripts\python.exe" (
    start "" ".venv\Scripts\python.exe" "live_monitor.py"
    exit /b 0
)

where pythonw >nul 2>&1
if %errorlevel%==0 (
    start "" pythonw "live_monitor.py"
    exit /b 0
)

where python >nul 2>&1
if %errorlevel%==0 (
    start "" python "live_monitor.py"
    exit /b 0
)

echo ERROR: Python was not found.
echo Please install Python or create the project's .venv environment.
echo.
pause
