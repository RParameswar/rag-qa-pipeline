@echo off
REM One-command setup for Windows. Run from the project folder: setup.bat
cd /d "%~dp0"

python --version >nul 2>&1
if errorlevel 1 (
  echo Python was not found. Install Python 3.11 or 3.12 from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH", then run setup.bat again.
  pause
  exit /b 1
)

if not exist venv (
  echo [1/5] Creating virtual environment...
  python -m venv venv
)
call venv\Scripts\activate.bat

echo [2/5] Installing packages (this takes a few minutes the first time)...
python -m pip install --upgrade pip -q
pip install -r requirements.txt -q
if errorlevel 1 ( echo Package install failed. & pause & exit /b 1 )

if not exist .env (
  echo [3/5] Get a free key at https://console.groq.com/keys
  set /p GROQ_KEY=Paste your Groq API key and press Enter: 
  call :writekey
) else (
  echo [3/5] .env already exists - keeping your key.
)

echo [4/5] Running tests...
pytest -q

echo [5/5] Building the search index from docs\ ...
python ingest.py

echo.
echo Setup complete. Start the app with:  run.bat
pause
exit /b 0

:writekey
>.env echo GROQ_API_KEY=%GROQ_KEY%
exit /b 0
