@echo off
setlocal
cd /d "%~dp0"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import streamlit, sklearn, folium, streamlit_folium, pandas, PIL, plotly" >nul 2>&1
if errorlevel 1 (
  echo Python 3.11 or newer and the core packages are required.
  echo Follow the clean setup in README.md and try again.
  pause
  exit /b 1
)
set "HF_HUB_OFFLINE=1"
echo Open http://127.0.0.1:8501 in your browser. Press Ctrl+C to stop.
"%PY%" -m streamlit run app.py --server.port 8501 --server.address 127.0.0.1
if errorlevel 1 pause
