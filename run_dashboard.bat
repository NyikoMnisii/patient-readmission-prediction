@echo off
REM Quick launcher for Streamlit dashboard (Windows)

echo.
echo ============================================================
echo   Hospital Readmission Prediction Dashboard
echo ============================================================
echo.
echo Starting Streamlit dashboard...
echo.

REM Activate virtual environment if it exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
)

REM Run Streamlit
streamlit run dashboard_app.py

pause

