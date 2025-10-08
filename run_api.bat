@echo off
REM Quick launcher for Flask API (Windows)

echo.
echo ============================================================
echo   Hospital Readmission Prediction API Server
echo ============================================================
echo.
echo Starting Flask API server...
echo.

REM Activate virtual environment if it exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Run Flask API
python api_server.py

pause

