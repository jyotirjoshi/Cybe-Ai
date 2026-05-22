#!/usr/bin/env bash
# TruthShield Complete Startup Script

echo "🛡️  Starting TruthShield AI Platform..."
echo "========================================"

# Check if Docker is running
if ! docker info > /dev/null 2>&1; then
    echo "❌ Docker is not running. Please start Docker first."
    exit 1
fi

# Start infrastructure services
echo "📦 Starting infrastructure services (Redis, PostgreSQL, Prometheus, Grafana)..."
docker compose up -d redis postgres prometheus grafana

# Wait for services to be ready
echo "⏳ Waiting for services to be ready..."
sleep 10

# Check Redis
echo "🔍 Checking Redis..."
docker compose exec -T redis redis-cli ping || echo "⚠️  Redis not responding"

# Check PostgreSQL
echo "🔍 Checking PostgreSQL..."
docker compose exec -T postgres pg_isready -U truthshield || echo "⚠️  PostgreSQL not responding"

# Start API server
echo "🚀 Starting TruthShield API server..."
docker compose up -d api

# Start Celery workers
echo "⚙️  Starting Celery workers..."
docker compose up -d worker

# Wait for API to be ready
echo "⏳ Waiting for API to be ready..."
sleep 5

echo ""
echo "✅ TruthShield is now running!"
echo "========================================"
echo "📊 Dashboard:    http://localhost:8000"
echo "📈 Prometheus:   http://localhost:9090"
echo "📉 Grafana:      http://localhost:3000"
echo "🔍 API Health:   http://localhost:8000/health"
echo "📊 Metrics:      http://localhost:8000/metrics"
echo "========================================"
echo ""
echo "To view logs:"
echo "  docker compose logs -f api"
echo "  docker compose logs -f worker"
echo ""
echo "To stop all services:"
echo "  docker compose down"
echo ""
