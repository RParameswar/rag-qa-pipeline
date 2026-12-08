#!/usr/bin/env bash
# One-command setup for Mac/Linux. Run from the project folder: bash setup.sh
set -e
cd "$(dirname "$0")"
PY=$(command -v python3 || command -v python) || { echo "Install Python 3.11+ from https://www.python.org/downloads/"; exit 1; }

[ -d venv ] || { echo "[1/5] Creating virtual environment..."; "$PY" -m venv venv; }
source venv/bin/activate

echo "[2/5] Installing packages (a few minutes the first time)..."
pip install --upgrade pip -q
pip install -r requirements.txt -q

if [ ! -f .env ]; then
  echo "[3/5] Get a free key at https://console.groq.com/keys"
  read -r -p "Paste your Groq API key and press Enter: " KEY
  printf 'GROQ_API_KEY=%s\n' "$KEY" > .env
else
  echo "[3/5] .env already exists - keeping your key."
fi

echo "[4/5] Running tests..."
pytest -q

echo "[5/5] Building the search index from docs/ ..."
python ingest.py

echo; echo "Setup complete. Start the app with:  bash run.sh"
