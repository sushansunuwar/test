@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Create the environment first: py -m venv .venv ^&^& .venv\Scripts\pip install -r requirements.txt
  pause
  exit /b 1
)
start "Football AI Daily Collector" cmd /k ".venv\Scripts\python.exe -m football_ai.scheduler"
start "Football AI Dashboard" cmd /k ".venv\Scripts\python.exe -m streamlit run app.py"
