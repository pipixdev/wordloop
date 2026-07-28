@echo off
setlocal

set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not exist "%PYTHON%" (
    echo First run detected. Setting up the environment...
    powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0setup.ps1"
    if errorlevel 1 (
        echo Setup failed.
        exit /b 1
    )
)

"%PYTHON%" "%~dp0wordloop.py" %*
