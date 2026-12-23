@echo off
setlocal EnableExtensions
REM One-time setup for Windows. Double-click or run:  setup.bat
cd /d "%~dp0"

REM Pick a compatible interpreter: Python 3.11, 3.12, or 3.13.
set "PY="
for %%V in (3.11 3.12 3.13) do (
  if not defined PY (
    py -%%V -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
    if not errorlevel 1 set "PY=py -%%V"
  )
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,11) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>nul
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo No compatible Python found. Install 64-bit Python 3.11, 3.12 or 3.13 from python.org
  echo and tick "Add python.exe to PATH", then run setup.bat again.
  pause
  exit /b 1
)
echo Using Python: %PY%

REM Reuse .venv only if it actually runs on this machine (a copied venv from another PC cannot).
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" -c "import sys" >nul 2>nul
  if errorlevel 1 (
    echo Existing .venv is broken on this machine. Recreating it...
    rmdir /s /q ".venv"
  )
)

if not exist ".venv\Scripts\python.exe" (
  echo Creating virtual environment...
  %PY% -m venv .venv
  if errorlevel 1 (
    echo Could not create the virtual environment.
    pause
    exit /b 1
  )
)

echo Installing dependencies. The first run downloads several hundred MB...
".venv\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 (echo Could not upgrade pip. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 (echo Dependency installation failed. See the messages above. & pause & exit /b 1)
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 (echo Installed packages have conflicting requirements. & pause & exit /b 1)

if not exist ".env" copy /Y ".env.example" ".env" >nul
echo.
echo Setup finished. Put your GEMINI_API_KEY in .env only if you want AI explanations,
echo then run run.bat
pause
