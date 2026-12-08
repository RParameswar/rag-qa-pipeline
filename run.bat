@echo off
REM Start the web app. Run from the project folder: run.bat
cd /d "%~dp0"
if not exist venv ( echo Run setup.bat first. & pause & exit /b 1 )
call venv\Scripts\activate.bat
if not exist chroma_db python ingest.py
streamlit run app.py
