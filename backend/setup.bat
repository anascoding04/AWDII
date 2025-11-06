@echo off
echo ====================================
echo RAG Benchmark API - Setup Script
echo ====================================
echo.

echo [1/5] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment
    echo Make sure Python 3.10+ is installed
    pause
    exit /b 1
)

echo [2/5] Activating virtual environment...
call venv\Scripts\activate.bat

echo [3/5] Installing dependencies...
pip install -r requirements.txt
if errorlevel 1 (
    echo ERROR: Failed to install dependencies
    pause
    exit /b 1
)

echo [4/5] Checking for .env file...
if not exist .env (
    echo .env file not found. Copying from .env.example...
    copy .env.example .env
    echo.
    echo IMPORTANT: Please edit .env file with your database credentials!
    echo.
)

echo [5/5] Setup complete!
echo.
echo ====================================
echo Next steps:
echo ====================================
echo 1. Edit .env file with your database settings
echo 2. Create MySQL database: rag_benchmark
echo 3. Run: uvicorn app.main:app --reload
echo 4. Visit: http://127.0.0.1:8000/docs
echo ====================================
echo.
pause
