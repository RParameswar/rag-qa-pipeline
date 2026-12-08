#!/usr/bin/env bash
# Start the web app. Run from the project folder: bash run.sh
cd "$(dirname "$0")"
[ -d venv ] || { echo "Run: bash setup.sh first"; exit 1; }
source venv/bin/activate
[ -d chroma_db ] || python ingest.py
streamlit run app.py
