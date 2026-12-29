@echo off
setlocal
cd /d "%~dp0"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%~dp0.venv\Scripts\python.exe"
if not exist "%PYW%" exit /b 2
start "" "%PYW%" "%~dp0src\update_daily.py" --watch
exit /b 0
