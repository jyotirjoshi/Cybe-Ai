# 🛡️ TruthShield Complete Setup Guide

This guide will walk you through setting up the complete TruthShield AI platform from scratch.

## 📋 Prerequisites

### Required Software
- **Python 3.10+** - [Download](https://www.python.org/downloads/)
- **Docker Desktop** - [Download](https://www.docker.com/products/docker-desktop/)
- **Git** - [Download](https://git-scm.com/downloads)

### Optional (for GPU acceleration)
- **NVIDIA GPU** with CUDA support
- **CUDA Toolkit 11.8+** - [Download](https://developer.nvidia.com/cuda-downloads)
- **cuDNN** - [Download](https://developer.nvidia.com/cudnn)

### System Requirements
- **RAM**: 8GB minimum, 16GB+ recommended
- **Storage**: 20GB free space
- **CPU**: 4+ cores recommended
- **GPU**: NVIDIA GPU with 6GB+ VRAM (optional but recommended)

## 🚀 Installation Steps

### Step 1: Clone the Repository

```bash
git clone https://github.com/yourusername/truthshield.git
cd truthshield
```

### Step 2: Create Virtual Environment

**Windows:**
```cmd
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note:** This may take 10-15 minutes as it downloads AI models and dependencies.

### Step 4: Configure Environment

Copy the example environment file:

```bash
cp .env.example .env
```

Edit `.env` and update the following:

```env
# Generate a secure secret key
SECRET_KEY=your-secret-key-here

# Set database password
POSTGRES_PASSWORD=your-secure-password

# Configure GPU (if available)
CUDA_VISIBLE_DEVICES=0
USE_GPU=true
```

**Generate a secure secret key:**
```bash
python -c "import secrets; print(secrets.token_urlsafe(32))"
```

### Step 5: Start Infrastructure Services

Start Docker services:

```bash
docker-compose up -d
```

This starts:
- Redis (task queue)
- PostgreSQL (database)
- Prometheus (metrics)
- Grafana (dashboards)

Verify services are running:

```bash
docker-compose ps
```

### Step 6: Initialize Database

Create database tables:

```bash
python -c "from truthshield.common.models import Base; from truthshield.common.db import engine; Base.metadata.create_all(bind=engine)"
```

### Step 7: Download AI Models

The first time you run the system, it will automatically download required AI models from Hugging Face. This may take 10-20 minutes depending on your internet speed.

To pre-download models:

```bash
python -c "from transformers import pipeline; pipeline('zero-shot-classification', model='facebook/bart-large-mnli')"
```

### Step 8: Start the API Server

**Option A: Direct Python (Development)**

```bash
uvicorn truthshield.orchestrator.main:app --reload --port 8000
```

**Option B: Docker (Production)**

```bash
docker-compose up -d api
```

### Step 9: Start Celery Workers

Open a new terminal and activate the virtual environment, then:

**Option A: Direct Python (Development)**

```bash
celery -A truthshield.tasks.celery_app.celery_app worker --loglevel=info --concurrency=4
```

**Option B: Docker (Production)**

```bash
docker-compose up -d worker
```

### Step 10: Verify Installation

Run the test script:

```bash
python scripts/test_api.py
```

Or manually check:

```bash
# Check health
curl http://localhost:8000/health

# Check metrics
curl http://localhost:8000/metrics

# Open dashboard
# Navigate to http://localhost:8000 in your browser
```

## 🎯 Quick Start Usage

### Using the Web Dashboard

1. Open http://localhost:8000 in your browser
2. Drag and drop a file or click to upload
3. Wait for analysis (typically 5-30 seconds)
4. View comprehensive results with authenticity scores

### Using the CLI

```bash
# Analyze a file
python truthshield/cli.py analyze path/to/file.txt

# Check system health
python truthshield/cli.py health

# List datasets
python truthshield/cli.py dataset list

# List trained models
python truthshield/cli.py model list
```

### Using the API

```bash
# Upload file
curl -F "file=@example.txt" http://localhost:8000/upload

# Get result (replace JOB_ID with actual job ID)
curl http://localhost:8000/result/JOB_ID
```

## 📊 Accessing Monitoring Dashboards

### Prometheus (Metrics)
- URL: http://localhost:9090
- View raw metrics and create queries
- Example query: `truthshield_inference_total`

### Grafana (Visualization)
- URL: http://localhost:3000
- Default credentials: `admin` / `admin`
- Import dashboard from `monitoring/grafana-dashboard.json`

## 🔧 Configuration Options

### GPU Configuration

If you have an NVIDIA GPU:

```env
# .env file
CUDA_VISIBLE_DEVICES=0  # Use first GPU
USE_GPU=true
```

Verify GPU is detected:

```bash
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

### Worker Scaling

Scale Celery workers for better performance:

```bash
# Docker
docker-compose up -d --scale worker=4

# Direct Python (run multiple terminals)
celery -A truthshield.tasks.celery_app.celery_app worker --loglevel=info --concurrency=2
```

### Database Configuration

Switch to PostgreSQL for production:

```env
DATABASE_URL=postgresql://truthshield:password@localhost:5432/truthshield
```

## 🧪 Running Tests

Run the complete test suite:

```bash
# API tests
python scripts/test_api.py

# Unit tests (when available)
pytest tests/ -v

# With coverage
pytest tests/ --cov=truthshield --cov-report=html
```

## 🐛 Troubleshooting

### Issue: Docker services won't start

**Solution:**
```bash
# Stop all services
docker-compose down

# Remove volumes
docker-compose down -v

# Restart
docker-compose up -d
```

### Issue: Port already in use

**Solution:**
```bash
# Find process using port 8000
# Windows
netstat -ano | findstr :8000

# Linux/Mac
lsof -i :8000

# Kill the process or change port in docker-compose.yml
```

### Issue: Out of memory errors

**Solution:**
- Reduce worker concurrency: `--concurrency=2`
- Reduce batch size in AI engines
- Add more RAM or use swap space
- Process smaller files

### Issue: GPU not detected

**Solution:**
```bash
# Verify CUDA installation
nvidia-smi

# Check PyTorch CUDA support
python -c "import torch; print(torch.cuda.is_available())"

# Reinstall PyTorch with CUDA
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Issue: Models downloading slowly

**Solution:**
- Use a VPN if Hugging Face is slow in your region
- Pre-download models manually
- Use a local model cache

### Issue: Celery worker not processing tasks

**Solution:**
```bash
# Check Redis connection
docker-compose exec redis redis-cli ping

# Check worker logs
docker-compose logs worker

# Restart worker
docker-compose restart worker
```

## 📚 Next Steps

1. **Read the Documentation**
   - [API Documentation](docs/API.md)
   - [Architecture Guide](docs/ARCHITECTURE.md)
   - [Training Guide](docs/TRAINING.md)

2. **Explore Features**
   - Upload different media types
   - Check monitoring dashboards
   - Try the CLI commands

3. **Customize**
   - Train custom models
   - Add new AI engines
   - Configure security settings

4. **Deploy to Production**
   - Set up SSL/TLS
   - Configure authentication
   - Scale workers
   - Set up backups

## 🆘 Getting Help

- **Documentation**: https://docs.truthshield.ai
- **Issues**: https://github.com/yourusername/truthshield/issues
- **Discussions**: https://github.com/yourusername/truthshield/discussions
- **Email**: support@truthshield.ai

## ✅ Installation Checklist

- [ ] Python 3.10+ installed
- [ ] Docker Desktop installed and running
- [ ] Repository cloned
- [ ] Virtual environment created and activated
- [ ] Dependencies installed
- [ ] Environment variables configured
- [ ] Docker services started
- [ ] Database initialized
- [ ] API server running
- [ ] Celery worker running
- [ ] Test script passed
- [ ] Dashboard accessible at http://localhost:8000

---

**Congratulations! 🎉 TruthShield is now fully set up and ready to use!**
