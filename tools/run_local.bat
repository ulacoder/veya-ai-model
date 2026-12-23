@echo off
rem Veya AI: run the full model on this laptop, no internet needed after the first setup.
rem First run (needs internet once): creates .venv and installs packages. Then it works offline.
setlocal
cd /d "%~dp0\.."

where python >nul 2>nul
if errorlevel 1 (
  echo Python not found. Install Python 3.11-3.13 from python.org and tick "Add to PATH".
  pause
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creating .venv and installing packages - needs internet ONCE...
  python -m venv .venv || goto :fail
  ".venv\Scripts\python.exe" -m pip install --upgrade pip || goto :fail
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto :fail
)

if not exist "model_bundle\ensemble\vit.weights" (
  echo [2/3] Joining ViT weights from parts...
  copy /b "model_bundle\ensemble\vit.weights.part-0"+"model_bundle\ensemble\vit.weights.part-1"+"model_bundle\ensemble\vit.weights.part-2"+"model_bundle\ensemble\vit.weights.part-3" "model_bundle\ensemble\vit.weights" >nul || goto :fail
)

echo [3/3] Starting Veya AI on http://127.0.0.1:8000  (close this window to stop)
echo Open tools\local_demo.html in a browser and upload a fundus photo.
start "" "%~dp0local_demo.html"
set ORT_THREADS=4
".venv\Scripts\python.exe" -m uvicorn main:app --host 127.0.0.1 --port 8000
goto :eof

:fail
echo Setup failed. Check the message above (internet is needed only for the first run).
pause
exit /b 1
