# 🛡️ TruthShield - AI-Powered Content Authenticity Platform

**TruthShield** is a production-ready, distributed AI architecture for analyzing digital content authenticity. It uses multiple specialized AI engines to detect fake news, deepfakes, AI-generated content, image manipulation, voice cloning, and other forms of digital deception.

## 🌟 Features

### AI Engines
- **Fake News Detection** - NLP-based analysis for misinformation and propaganda
- **AI-Generated Text Detection** - Identifies content from LLMs and generative AI
- **Deepfake Video Detection** - Frame-by-frame analysis with temporal consistency checks
- **Image Forensics** - EXIF analysis, noise patterns, GAN fingerprints, clone detection
- **Audio Forensics** - Voice cloning detection, spectrogram analysis, splicing detection
- **Confidence Scoring** - Aggregates results from multiple AI engines
- **Explainable AI** - Human-readable explanations and visual indicators

### Infrastructure
- **Distributed Architecture** - Microservice-based design with independent AI modules
- **Asynchronous Processing** - Celery task queue for GPU-intensive operations
- **Vector Database** - ChromaDB for embedding similarity search
- **Model Training** - Continuous training and retraining infrastructure
- **Monitoring & Observability** - Prometheus metrics and Grafana dashboards
- **Security** - JWT authentication, rate limiting, adversarial attack detection
- **Scalability** - Docker containerization and Kubernetes-ready

## 🚀 Quick Start

### Prerequisites
- Python 3.10+
- Docker & Docker Compose
- Redis
- PostgreSQL (optional, SQLite by default)
- GPU (optional, for faster inference)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/truthshield.git
cd truthshield
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Start infrastructure with Docker**
```bash
docker-compose up -d
```

5. **Run database migrations**
```bash
alembic upgrade head
```

6. **Start the API server**
```bash
uvicorn truthshield.orchestrator.main:app --reload --port 8000
```

7. **Start Celery worker** (in another terminal)
```bash
celery -A truthshield.tasks.celery_app.celery_app worker --loglevel=info
```

8. **Access the dashboard**
Open http://localhost:8000 in your browser

## 📊 Architecture

### System Components

```
┌─────────────────────────────────────────────────────────────┐
│                     TruthShield Platform                     │
├─────────────────────────────────────────────────────────────┤
│                                                               │
│  ┌──────────────┐      ┌──────────────┐                     │
│  │   Frontend   │─────▶│ Orchestrator │                     │
│  │  Dashboard   │      │     API      │                     │
│  └──────────────┘      └──────┬───────┘                     │
│                               │                              │
│                               ▼                              │
│                        ┌──────────────┐                      │
│                        │ Task Queue   │                      │
│                        │   (Celery)   │                      │
│                        └──────┬───────┘                      │
│                               │                              │
│         ┌─────────────────────┼─────────────────────┐       │
│         ▼                     ▼                     ▼       │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐ │
│  │ Fake News   │      │  Deepfake   │      │   Image     │ │
│  │  Detector   │      │  Detector   │      │  Forensics  │ │
│  └─────────────┘      └─────────────┘      └─────────────┘ │
│         │                     │                     │       │
│         ▼                     ▼                     ▼       │
│  ┌─────────────┐      ┌─────────────┐      ┌─────────────┐ │
│  │ AI Text     │      │   Audio     │      │ Confidence  │ │
│  │  Detector   │      │  Forensics  │      │   Scorer    │ │
│  └─────────────┘      └─────────────┘      └─────────────┘ │
│                               │                              │
│                               ▼                              │
│                        ┌──────────────┐                      │
│                        │ Explainable  │                      │
│                        │      AI      │                      │
│                        └──────────────┘                      │
│                                                               │
├─────────────────────────────────────────────────────────────┤
│  Storage: PostgreSQL │ Redis │ Vector DB │ Model Registry   │
├─────────────────────────────────────────────────────────────┤
│  Monitoring: Prometheus │ Grafana │ Audit Logs              │
└─────────────────────────────────────────────────────────────┘
```

### AI Processing Pipeline

1. **Upload** - Content uploaded via API or dashboard
2. **Media Detection** - Automatic media type identification
3. **Routing** - Content routed to appropriate AI engines
4. **Parallel Analysis** - Multiple AI engines process simultaneously
5. **Aggregation** - Confidence scorer combines results
6. **Explainability** - Generate human-readable explanations
7. **Storage** - Results stored in database and vector store
8. **Response** - Return comprehensive analysis report

## 🔧 Configuration

### Environment Variables

Create a `.env` file:

```env
# Database
DATABASE_URL=postgresql://truthshield:password@localhost:5432/truthshield

# Redis
REDIS_URL=redis://localhost:6379/0

# Security
SECRET_KEY=your-secret-key-change-in-production
ACCESS_TOKEN_EXPIRE_MINUTES=30

# AI Models
MODEL_CACHE_DIR=./models
VECTOR_DB_DIR=./vector_db

# Monitoring
PROMETHEUS_ENABLED=true
GRAFANA_PASSWORD=admin

# GPU
CUDA_VISIBLE_DEVICES=0
```

## 📡 API Endpoints

### Upload Content
```bash
POST /upload
Content-Type: multipart/form-data

curl -F "file=@example.jpg" http://localhost:8000/upload
```

### Get Analysis Result
```bash
GET /result/{job_id}

curl http://localhost:8000/result/abc123
```

### Health Check
```bash
GET /health

curl http://localhost:8000/health
```

### Metrics (Prometheus)
```bash
GET /metrics

curl http://localhost:8000/metrics
```

### Statistics
```bash
GET /api/stats

curl http://localhost:8000/api/stats
```

## 🧪 Testing

Run tests:
```bash
pytest tests/ -v --cov=truthshield
```

Run specific test:
```bash
pytest tests/test_fake_news_detector.py -v
```

## 📈 Monitoring

### Prometheus
Access Prometheus at http://localhost:9090

### Grafana
Access Grafana at http://localhost:3000
- Default credentials: admin/admin
- Import TruthShield dashboard from `monitoring/grafana-dashboard.json`

### Key Metrics
- `truthshield_inference_total` - Total inferences by engine
- `truthshield_inference_duration_seconds` - Inference latency
- `truthshield_authenticity_score` - Score distribution
- `truthshield_gpu_utilization_percent` - GPU usage
- `truthshield_queue_size` - Task queue backlog

## 🔒 Security

### Authentication
TruthShield supports JWT-based authentication:

```python
# Generate token
POST /api/auth/token
{
  "username": "user",
  "password": "password"
}

# Use token
GET /api/protected
Authorization: Bearer <token>
```

### Rate Limiting
- Default: 100 requests per minute per IP
- Configurable per endpoint

### Adversarial Attack Detection
- Prompt injection detection
- Malicious payload filtering
- Input validation

## 🎓 Training Custom Models

### Train Fake News Classifier
```python
from truthshield.ai_engines.model_trainer import ModelTrainer

trainer = ModelTrainer()

train_data = [
    {"text": "Example news article", "label": 0},  # 0=Authentic
    {"text": "Fake news example", "label": 3},     # 3=Fake
]

result = trainer.train_fake_news_classifier(
    train_data=train_data,
    val_data=val_data,
    epochs=3
)
```

### Train Deepfake Detector
```python
train_data = [
    {"video_path": "real_video.mp4", "label": 0},
    {"video_path": "fake_video.mp4", "label": 1},
]

result = trainer.train_deepfake_detector(
    train_data=train_data,
    val_data=val_data,
    epochs=10
)
```

## 🚢 Production Deployment

### Docker Compose (Recommended)
```bash
docker-compose up -d
```

### Kubernetes
```bash
kubectl apply -f k8s/
```

### Scaling Workers
```bash
docker-compose up -d --scale worker=4
```

## 📚 Documentation

- [API Documentation](docs/API.md)
- [Architecture Guide](docs/ARCHITECTURE.md)
- [AI Engines](docs/AI_ENGINES.md)
- [Training Guide](docs/TRAINING.md)
- [Security Guide](docs/SECURITY.md)
- [Deployment Guide](docs/DEPLOYMENT.md)

## 🤝 Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## 📄 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file.

## 🙏 Acknowledgments

- Hugging Face Transformers
- OpenCV
- Librosa
- ChromaDB
- FastAPI
- Celery

## 📞 Support

- Documentation: https://docs.truthshield.ai
- Issues: https://github.com/yourusername/truthshield/issues
- Email: support@truthshield.ai

## 🗺️ Roadmap

- [ ] Real-time video stream analysis
- [ ] Multi-language support (50+ languages)
- [ ] Blockchain-based content verification
- [ ] Mobile SDK (iOS/Android)
- [ ] Browser extension
- [ ] API rate limiting tiers
- [ ] Advanced threat intelligence integration
- [ ] Federated learning support
- [ ] Edge deployment optimization

---

**Built with ❤️ for digital truth and authenticity**
