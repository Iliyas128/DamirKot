@echo off
REM Quick start script for Windows

echo ============================================================
echo Digital Inspector - Full Pipeline
echo ============================================================
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    echo Activating virtual environment...
    call venv\Scripts\activate.bat
) else (
    echo WARNING: Virtual environment not found at venv\
    echo Running with system Python...
    echo.
)

REM Check setup
echo Step 1: Checking setup...
echo.
python check_setup.py
if errorlevel 1 (
    echo.
    echo ERROR: Setup check failed!
    echo Please fix the issues above and try again.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Step 2: Running full pipeline
echo ============================================================
echo.
echo This will:
echo   - Convert PDFs to images
echo   - Create YOLO dataset
echo   - Train YOLOv8 model (may take 1-3 hours)
echo   - Validate the model
echo.
echo Press Ctrl+C to cancel, or
pause

python main.py --mode full

echo.
echo ============================================================
echo Pipeline completed!
echo ============================================================
echo.
echo Model saved at: models\best.pt
echo.
echo To run inference on a document:
echo   python main.py --mode inference --model models\best.pt --document test.pdf
echo.
pause


