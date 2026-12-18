@echo off
title AWAAZ first-time setup
cd /d "%~dp0"
echo.
echo  AWAAZ first-time setup. This needs internet and takes a few minutes.
echo.
py -3.12 --version >nul 2>&1
if errorlevel 1 (
  echo  Python 3.12 was not found. Install it with:
  echo     winget install Python.Python.3.12
  echo  then run this file again.
  pause
  exit /b
)
if not exist ".venv\Scripts\activate.bat" py -3.12 -m venv .venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
echo.
where ffmpeg >nul 2>&1
if errorlevel 1 (
  echo  ffmpeg is missing. MP3, M4A and video uploads need it. Install with:
  echo     winget install Gyan.FFmpeg
  echo  then close and reopen this window.
)
echo.
python check_setup.py
echo.
pause
