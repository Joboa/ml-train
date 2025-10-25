@echo off
REM =====================================================================
REM This script runs locally on Windows (no SLURM directives)
REM =====================================================================

echo Starting Experiment data training...

REM =====================================================================
REM Load environment variables from .env file
REM =====================================================================
if exist ".env" (
    for /f "usebackq tokens=1,2 delims== " %%A in (".env") do (
        set "%%A=%%B"
    )
) else (
    echo .env file not found!
    exit  /b 1
)

echo Using SOURCEDIR=%SOURCEDIR%

REM [MAKE CHANGES HERE]
REM Create and activate virtual environment
echo Creating Python virtual environment...
REM python -m venv "%SOURCEDIR%\venv"

REM call "%SOURCEDIR%\venv\Scripts\activate.bat"

REM Upgrade pip and install requirements
echo Installing dependencies...
REM python -m pip install --upgrade pip
REM python -m pip install -r requirements.txt

REM Split data into train/test
echo Splitting data into train/test...
python "%SOURCEDIR%\extract_data.py"
if %errorlevel% neq 0 (
    echo Data extraction failed. Exiting.
    exit /b 1
)

REM Start training
echo Starting training...
python "%SOURCEDIR%\run.py" --operation both --skip --h 154 --w 206

echo Training completed successfully.
pause
