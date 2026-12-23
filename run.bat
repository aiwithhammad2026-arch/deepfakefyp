@echo off
setlocal EnableExtensions
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Run setup.bat first.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -c "import sys" >nul 2>nul
if errorlevel 1 (
  echo The virtual environment is broken on this machine. Run setup.bat to repair it.
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py %*
