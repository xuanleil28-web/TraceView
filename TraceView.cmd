@echo off
setlocal
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\TraceView-release\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Please follow README.md to install TraceView first.
  pause
  exit /b 1
)
if not defined TRACEVIEW_EXTERNAL if not exist "external\" if exist "..\TraceView-release\external\" set "TRACEVIEW_EXTERNAL=%~dp0..\TraceView-release\external"
if not defined TRACEVIEW_SAMPLES if not exist "TGIF_Day6\" if exist "..\TGIF_Day6\validation.csv" set "TRACEVIEW_SAMPLES=%~dp0..\TGIF_Day6"
set "TRACEVIEW_LEGACY="
if /i "%~1"=="legacy" set "TRACEVIEW_LEGACY=1"
"%PY%" -I -B -X utf8 -u app\server.py
if errorlevel 1 pause
