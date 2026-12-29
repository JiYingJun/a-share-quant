@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"
set "PYTHONIOENCODING=utf-8"
set "PY=%~dp0.venv\Scripts\python.exe"
set "LOG=%~dp0data\auto_update.log"
if not exist "%~dp0data" mkdir "%~dp0data"
if not exist "%PY%" (
    echo ERROR: python not found at %PY% >> "%LOG%"
    exit /b 2
)
echo ===== start daily update ===== >> "%LOG%"
"%PY%" "%~dp0src\update_daily.py" >> "%LOG%" 2>&1
set "RC=%ERRORLEVEL%"
echo ===== exit code %RC% ===== >> "%LOG%"
exit /b %RC%
