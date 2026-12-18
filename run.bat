@echo off
setlocal
cd /d "%~dp0"

title Silent Eyes - Assistive AAC
echo ============================================================
echo     SILENT EYES - ASSISTIVE NEURAL AAC
echo ============================================================
echo.

if not exist "venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found at "%~dp0venv\Scripts\python.exe".
    echo Please create it and install dependencies:
    echo   python -m venv venv
    echo   venv\Scripts\pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)

echo Starting Silent Eyes...
echo Logs will be written to: "%~dp0logs\silent_eyes.log"
echo.

"venv\Scripts\python.exe" -m src.app

if errorlevel 1 (
    echo.
    echo [ERROR] Silent Eyes exited with an error.
    echo Check "%~dp0logs\silent_eyes.log" for details.
) else (
    echo.
    echo Silent Eyes closed cleanly.
)

echo.
pause
endlocal
