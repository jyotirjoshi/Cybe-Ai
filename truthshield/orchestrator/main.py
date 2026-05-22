import os
import shutil
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException, Request, Depends
from fastapi.responses import JSONResponse, FileResponse, Response
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
import json
from truthshield.utils.media import detect_media_type
from truthshield.tasks.ai_tasks import analyze_content
from truthshield.common import db as db_module
from truthshield.common.models import Base, AnalysisResult
from truthshield.monitoring.metrics import metrics_collector
from truthshield.security.auth import security_manager, get_current_user
from prometheus_client import CONTENT_TYPE_LATEST
import time

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
FRONTEND_DIR = os.path.join(BASE_DIR, "frontend")
UPLOAD_DIR = os.path.abspath(UPLOAD_DIR)
os.makedirs(UPLOAD_DIR, exist_ok=True)

Base.metadata.create_all(bind=db_module.engine)

app = FastAPI(
    title="TruthShield Orchestrator",
    description="Distributed AI Architecture for Digital Content Authenticity Analysis",
    version="1.0.0"
)

# Dev CORS
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"], allow_credentials=True)

# Middleware for metrics and security
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start_time = time.time()
    
    # Check IP blocking
    client_ip = request.client.host
    if security_manager.is_ip_blocked(client_ip):
        return JSONResponse(
            status_code=403,
            content={"detail": "Access forbidden"}
        )
    
    # Check rate limiting
    if not security_manager.check_rate_limit(client_ip, max_requests=100, window_seconds=60):
        return JSONResponse(
            status_code=429,
            content={"detail": "Rate limit exceeded"}
        )
    
    response = await call_next(request)
    
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    
    return response

# Serve frontend
os.makedirs(FRONTEND_DIR, exist_ok=True)
app.mount("/static", StaticFiles(directory=FRONTEND_DIR), name="static")

@app.post("/upload")
async def upload(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename)[1]
    job_id = uuid.uuid4().hex
    dest = os.path.join(UPLOAD_DIR, f"{job_id}{suffix}")
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)
    media_type = detect_media_type(dest, content_type=file.content_type)
    # trigger asynchronous analyze
    analyze_content.delay(dest, media_type, job_id=job_id)
    return JSONResponse({"job_id": job_id, "media_type": media_type})

@app.get("/result/{job_id}")
def get_result(job_id: str):
    session = db_module.SessionLocal()
    try:
        rec = session.query(AnalysisResult).filter(AnalysisResult.job_id == job_id).first()
        if not rec:
            raise HTTPException(status_code=404, detail="job not found")
        # return parsed JSON result
        try:
            result_parsed = json.loads(rec.result_json)
        except Exception:
            result_parsed = rec.result_json
        return JSONResponse(content={"job_id": rec.job_id, "filename": rec.filename, "media_type": rec.media_type, "result": result_parsed})
    finally:
        session.close()


@app.get("/")
def dashboard_index():
    index_file = os.path.join(FRONTEND_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    raise HTTPException(status_code=404, detail="Dashboard not found")

@app.get("/health")
def health_check():
    """Health check endpoint for monitoring."""
    health = metrics_collector.get_health_status()
    return JSONResponse(content=health)

@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    metrics_collector.update_system_metrics()
    return Response(
        content=metrics_collector.get_metrics(),
        media_type=CONTENT_TYPE_LATEST
    )

@app.get("/api/stats")
def get_stats():
    """Get system statistics."""
    session = db_module.SessionLocal()
    try:
        total_analyses = session.query(AnalysisResult).count()
        
        # Get recent analyses
        recent = session.query(AnalysisResult).order_by(
            AnalysisResult.created_at.desc()
        ).limit(10).all()
        
        return JSONResponse(content={
            "total_analyses": total_analyses,
            "recent_analyses": [
                {
                    "job_id": r.job_id,
                    "filename": r.filename,
                    "media_type": r.media_type,
                    "created_at": r.created_at.isoformat() if r.created_at else None
                }
                for r in recent
            ],
            "health": metrics_collector.get_health_status()
        })
    finally:
        session.close()

@app.post("/api/security/report")
async def report_security_issue(request: Request):
    """Report security issue or adversarial attack."""
    data = await request.json()
    
    security_manager.audit_log_event(
        event_type="security_report",
        user_id=None,
        details={
            "ip_address": request.client.host,
            "report": data
        }
    )
    
    return JSONResponse(content={"status": "reported"})
