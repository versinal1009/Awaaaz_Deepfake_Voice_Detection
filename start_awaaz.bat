@echo off
title AWAAZ backend - keep this window open
rem Runs from whatever folder this file is in
cd /d "%~dp0"
if not exist ".venv\Scripts\activate.bat" (
  echo.
  echo  First-time setup has not been done in this folder yet.
  echo  Double-click setup_awaaz.bat first, then run this file again.
  echo.
  pause
  exit /b
)
call .venv\Scripts\activate.bat
echo.
echo  Starting AWAAZ... your browser will open in a few seconds.
echo  Keep this window open while you use the site. Close it to stop.
echo.
start "" cmd /c "timeout /t 6 >nul & start http://localhost:8000"
uvicorn api:app --port 8000
pause
