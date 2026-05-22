# 🚀 TruthShield Quick Start (5 Minutes)

Get TruthShield running in 5 minutes!

## Prerequisites

- Python 3.10+
- Docker Desktop (running)

## Installation

### 1. Install Dependencies (2 minutes)

```bash
# Create virtual environment
python -m venv venv

# Activate (Windows)
venv\Scripts\activate

# Activate (Linux/Mac)
source venv/bin/activate

# Install packages
pip install -r requirements.txt
```

### 2. Start Services (1 minute)

```bash
# Start Docker services
docker compose up -d

# Wait 10 seconds for services to start
```

### 3. Start TruthShield (1 minute)

**Terminal 1 - API Server:**
```bash
uvicorn truthshield.orchestrator.main:app --reload --port 8000
```

**Terminal 2 - Worker:**
```bash
celery -A truthshield.tasks.celery_app.celery_app worker --loglevel=info
```

### 4. Test It! (1 minute)

Open your browser: **http://localhost:8000**

Or test with CLI:

```bash
# Create a test file
echo "Breaking news: Scientists discover miracle cure!" > test.txt

# Analyze it
python truthshield/cli.py analyze test.txt
```

## That's It! 🎉

Your TruthShield AI platform is now running!

## What You Can Do Now

### Upload Files
- Drag & drop any file to http://localhost:8000
- Supports: Text, Images, Videos, Audio

### View Results
- Authenticity scores
- Risk levels
- Threat classifications
- Detailed AI analysis

### Monitor System
- **Dashboard**: http://localhost:8000
- **Health**: http://localhost:8000/health
- **Metrics**: http://localhost:8000/metrics
- **Prometheus**: http://localhost:9090
- **Grafana**: http://localhost:3000

## Example Analysis

```bash
# Analyze suspicious text
python truthshield/cli.py analyze suspicious_article.txt

# Check system health
python truthshield/cli.py health

# View statistics
curl http://localhost:8000/api/stats
```

## Stop Services

```bash
# Stop Docker services
docker compose down

# Stop API and Worker (Ctrl+C in each terminal)
```

## Need Help?

- **Full Setup Guide**: See `SETUP_GUIDE.md`
- **Documentation**: See `README.md`
- **Implementation Details**: See `IMPLEMENTATION_SUMMARY.md`

## Troubleshooting

**Port 8000 already in use?**
```bash
# Change port
uvicorn truthshield.orchestrator.main:app --port 8001
```

**Docker not starting?**
```bash
# Check Docker is running
docker info

# Restart Docker Desktop
```

**Worker not processing?**
```bash
# Check Redis
docker compose exec redis redis-cli ping

# Should return: PONG
```

---

**You're all set! Start analyzing content for authenticity! 🛡️**
