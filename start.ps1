# Smart Document Assistant - PowerShell Launcher for Windows
$ErrorActionPreference = "Stop"

$scriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $scriptDir

Write-Host "===================================================" -ForegroundColor Cyan
Write-Host "    Smart Document Assistant - Windows Startup     " -ForegroundColor Cyan
Write-Host "===================================================" -ForegroundColor Cyan

# 1. Check Python virtual environment
$venvPython = Join-Path $scriptDir ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPython)) {
    Write-Host "[ERROR] Virtual environment not found in .venv!" -ForegroundColor Red
    Write-Host "Please create it first with:"
    Write-Host "    python -m venv .venv"
    Write-Host "    .\.venv\Scripts\pip install -r requirements.txt"
    exit 1
}

# 2. Check .env file
$envFile = Join-Path $scriptDir ".env"
$envExample = Join-Path $scriptDir ".env.example"
if (-not (Test-Path $envFile)) {
    Write-Host "[WARNING] .env file not found. Copying from .env.example..." -ForegroundColor Yellow
    Copy-Item $envExample $envFile
    Write-Host "Please edit .env and configure your GOOGLE_API_KEY before running queries." -ForegroundColor Yellow
}

# 3. Create required data folders
New-Item -ItemType Directory -Force -Path (Join-Path $scriptDir "data\uploads") | Out-Null
New-Item -ItemType Directory -Force -Path (Join-Path $scriptDir "data\chroma_db") | Out-Null

Write-Host "`n[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$scriptDir'; .\.venv\Scripts\activate; uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"

Write-Host "[INFO] Waiting for FastAPI backend to initialize and warm up model..." -ForegroundColor Gray
$ready = $false
for ($i = 0; $i -lt 25; $i++) {
    try {
        $resp = Invoke-RestMethod -Uri "http://127.0.0.1:8000/health" -TimeoutSec 1 -ErrorAction SilentlyContinue
        if ($resp -and $resp.status -eq "healthy") {
            $ready = $true
            Write-Host "[SUCCESS] Backend is ready and responding on port 8000!" -ForegroundColor Green
            break
        }
    } catch {}
    Start-Sleep -Seconds 1
}

Write-Host "`n[2/2] Starting Streamlit Frontend on http://localhost:8501 ..." -ForegroundColor Green
Start-Process powershell -ArgumentList "-NoExit", "-Command", "Set-Location '$scriptDir'; .\.venv\Scripts\activate; streamlit run frontend/app.py"

Write-Host "`n===================================================" -ForegroundColor Cyan
Write-Host "Both Backend and Frontend launched in new windows!" -ForegroundColor Cyan
Write-Host "- Backend API:  http://127.0.0.1:8000 (Swagger: /docs)" -ForegroundColor White
Write-Host "- Frontend UI:  http://localhost:8501" -ForegroundColor White
Write-Host "===================================================" -ForegroundColor Cyan
