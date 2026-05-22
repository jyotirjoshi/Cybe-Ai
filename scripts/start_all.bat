@echo off
REM TruthShield Complete Startup Script for Windows

echo ========================================
echo 🛡️  Starting TruthShield AI Platform...
echo ========================================
echo.

REM Check if Docker is running
docker info >nul 2>&1
if errorlevel 1 (
    echo ❌ Docker is not running. Please start Docker Desktop first.
    pause
    exit /b 1
)

REM Start infrastructure services
echo 📦 Starting infrastructure services...
docker compose up -d redis postgres prometheus grafana

REM Wait for services
echo ⏳ Waiting for services to be ready...
timeout /t 10 /nobreak >nul

REM Start API server
echo 🚀 Starting TruthShield API server...
docker compose up -d api

REM Start Celery workers
echo ⚙️  Starting Celery workers...
docker compose up -d worker

REM Wait for API
echo ⏳ Waiting for API to be ready...
timeout /t 5 /nobreak >nul

echo.
echo ✅ TruthShield is now running!
echo ========================================
echo 📊 Dashboard:    http://localhost:8000
echo 📈 Prometheus:   http://localhost:9090
echo 📉 Grafana:      http://localhost:3000
echo 🔍 API Health:   http://localhost:8000/health
echo 📊 Metrics:      http://localhost:8000/metrics
echo ========================================
echo.
echo To view logs:
echo   docker compose logs -f api
echo   docker compose logs -f worker
echo.
echo To stop all services:
echo   docker compose down
echo.
pause
