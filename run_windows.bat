@echo off
chcp 65001 >nul
setlocal

echo ============================================
echo   Daily Stock Analysis - Windows Runner
echo ============================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/3] Creating Python virtual environment...
    python -m venv .venv
    echo [2/3] Installing dependencies...
    .venv\Scripts\pip.exe install -r requirements.txt
)

set "CODES=%~1"
if "%CODES%"=="" (
    set /p CODES=Enter stock codes (e.g. MU,600519,hk00700): 
)

echo [3/3] Running analysis for %CODES% ...
.venv\Scripts\python.exe main.py context %CODES%

echo.
pause
