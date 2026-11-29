@echo off
setlocal enabledelayedexpansion

echo ===================================================
echo     Smart Document Assistant - Windows Startup
echo ===================================================

cd /d "%~dp0"

REM 1. Check Python virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo [ERROR] Virtual environment not found in .venv!
    echo Please create it first:
    echo     python -m venv .venv
    echo     .\.venv\Scripts\pip install -r requirements.txt
    pause
    exit /b 1
)

REM 2. Check .env file
if not exist ".env" (
    echo [WARNING] .env file not found. Creating from .env.example...
    copy .env.example .env >nul
    echo Please edit .env and insert your GOOGLE_API_KEY before querying!
)

REM 3. Ensure required directories exist
if not exist "data\uploads" mkdir "data\uploads"
if not exist "data\chroma_db" mkdir "data\chroma_db"

echo.
echo [1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...
start "Smart Document Assistant - FastAPI Backend" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\activate && uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

echo [INFO] Waiting for FastAPI backend to initialize and warm up model...
set READY=0
for /L %%i in (1,1,25) do (
    if !READY! equ 0 (
        .\.venv\Scripts\python.exe -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=1)" >nul 2>&1
        if !errorlevel! equ 0 (
            set READY=1
            echo [SUCCESS] Backend is ready and responding on port 8000!
        ) else (
            timeout /t 1 /nobreak >nul
        )
    )
)

echo.
echo [2/2] Starting Streamlit Frontend on http://localhost:8501 ...
start "Smart Document Assistant - Streamlit Frontend" cmd /k "cd /d "%~dp0" && .\.venv\Scripts\activate && streamlit run frontend/app.py"

echo.
echo ===================================================
echo Both Backend and Frontend have been launched!
echo - Backend API:  http://127.0.0.1:8000 (Docs: /docs)
echo - Frontend UI:  http://localhost:8501
echo ===================================================
