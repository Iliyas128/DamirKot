@echo off
REM Quick inference script for Windows

echo ============================================================
echo Digital Inspector - Inference
echo ============================================================
echo.

REM Check if virtual environment exists
if exist "venv\Scripts\activate.bat" (
    call venv\Scripts\activate.bat
)

REM Check if model exists
if not exist "models\best.pt" (
    echo ERROR: Model not found at models\best.pt
    echo Please train the model first:
    echo   python main.py --mode train
    echo.
    pause
    exit /b 1
)

REM Check if argument provided
if "%~1"=="" (
    echo Usage: run_inference.bat path\to\document.pdf
    echo.
    echo Example:
    echo   run_inference.bat test_document.pdf
    echo   run_inference.bat pdfs\document1.pdf
    echo.
    pause
    exit /b 1
)

REM Run inference
echo Running inference on: %~1
echo.

python main.py --mode inference --model models\best.pt --document "%~1"

echo.
echo ============================================================
echo Inference completed!
echo ============================================================
echo.
echo Check results in: inference_results\
echo.
pause


