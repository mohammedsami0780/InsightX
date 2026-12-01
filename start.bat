@echo off
setlocal
cd /d "%~dp0"
echo =====================================
echo        InsightX Launcher
echo =====================================
where py >nul 2>nul
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
%PY% --version
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or newer from https://www.python.org/downloads/ and enable Add Python to PATH.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 goto error
)
echo Installing/updating dependencies. This may take a few minutes on first run...
.venv\Scripts\python.exe -m pip install --upgrade pip
if errorlevel 1 goto error
.venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto error
echo Starting InsightX. Your browser should open automatically.
.venv\Scripts\python.exe -m streamlit run app.py
if errorlevel 1 goto error
goto end
:error
echo.
echo Startup failed. Read the error above, then see README.md troubleshooting.
pause
:end
endlocal
