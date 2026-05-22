"""
AI Monitoring & Observability Infrastructure
Tracks GPU utilization, inference latency, model accuracy, and system health.
"""
from prometheus_client import Counter, Histogram, Gauge, Info, generate_latest
from prometheus_client import CollectorRegistry, CONTENT_TYPE_LATEST
from typing import Dict, Any
import time
import psutil
import torch
from functools import wraps


# Create registry
registry = CollectorRegistry()

# Metrics
inference_counter = Counter(
    'truthshield_inference_total',
    'Total number of AI inferences',
    ['engine', 'media_type'],
    registry=registry
)

inference_duration = Histogram(
    'truthshield_inference_duration_seconds',
    'AI inference duration in seconds',
    ['engine', 'media_type'],
    registry=registry
)

inference_errors = Counter(
    'truthshield_inference_errors_total',
    'Total number of inference errors',
    ['engine', 'error_type'],
    registry=registry
)

authenticity_score = Histogram(
    'truthshield_authenticity_score',
    'Authenticity scores distribution',
    ['engine', 'media_type'],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
    registry=registry
)

gpu_utilization = Gauge(
    'truthshield_gpu_utilization_percent',
    'GPU utilization percentage',
    ['gpu_id'],
    registry=registry
)

gpu_memory_used = Gauge(
    'truthshield_gpu_memory_used_bytes',
    'GPU memory used in bytes',
    ['gpu_id'],
    registry=registry
)

cpu_utilization = Gauge(
    'truthshield_cpu_utilization_percent',
    'CPU utilization percentage',
    registry=registry
)

memory_used = Gauge(
    'truthshield_memory_used_bytes',
    'System memory used in bytes',
    registry=registry
)

queue_size = Gauge(
    'truthshield_queue_size',
    'Number of tasks in queue',
    ['queue_name'],
    registry=registry
)

active_workers = Gauge(
    'truthshield_active_workers',
    'Number of active Celery workers',
    registry=registry
)

model_info = Info(
    'truthshield_model',
    'Information about loaded AI models',
    registry=registry
)


class MetricsCollector:
    """Centralized metrics collection and monitoring."""
    
    def __init__(self):
        self.start_time = time.time()
    
    def track_inference(self, engine: str, media_type: str):
        """Decorator to track inference metrics."""
        def decorator(func):
            @wraps(func)
            def wrapper(*args, **kwargs):
                start_time = time.time()
                
                try:
                    # Execute inference
                    result = func(*args, **kwargs)
                    
                    # Track success
                    inference_counter.labels(engine=engine, media_type=media_type).inc()
                    
                    # Track duration
                    duration = time.time() - start_time
                    inference_duration.labels(engine=engine, media_type=media_type).observe(duration)
                    
                    # Track authenticity score if available
                    if isinstance(result, dict) and 'authenticity_score' in result:
                        score = result['authenticity_score']
                        authenticity_score.labels(engine=engine, media_type=media_type).observe(score)
                    
                    return result
                    
                except Exception as e:
                    # Track error
                    error_type = type(e).__name__
                    inference_errors.labels(engine=engine, error_type=error_type).inc()
                    raise
            
            return wrapper
        return decorator
    
    def update_system_metrics(self):
        """Update system resource metrics."""
        # CPU
        cpu_percent = psutil.cpu_percent(interval=1)
        cpu_utilization.set(cpu_percent)
        
        # Memory
        memory = psutil.virtual_memory()
        memory_used.set(memory.used)
        
        # GPU (if available)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                try:
                    # GPU utilization (requires nvidia-ml-py3)
                    import pynvml
                    pynvml.nvmlInit()
                    handle = pynvml.nvmlDeviceGetHandleByIndex(i)
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    mem_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
                    
                    gpu_utilization.labels(gpu_id=str(i)).set(util.gpu)
                    gpu_memory_used.labels(gpu_id=str(i)).set(mem_info.used)
                except:
                    # Fallback if nvidia-ml-py3 not available
                    pass
    
    def update_queue_metrics(self, queue_name: str, size: int):
        """Update queue size metrics."""
        queue_size.labels(queue_name=queue_name).set(size)
    
    def update_worker_count(self, count: int):
        """Update active worker count."""
        active_workers.set(count)
    
    def set_model_info(self, model_name: str, version: str, engine: str):
        """Set model information."""
        model_info.info({
            'model_name': model_name,
            'version': version,
            'engine': engine,
            'timestamp': str(int(time.time()))
        })
    
    def get_metrics(self) -> bytes:
        """Get Prometheus metrics in text format."""
        return generate_latest(registry)
    
    def get_health_status(self) -> Dict[str, Any]:
        """Get system health status."""
        cpu_percent = psutil.cpu_percent(interval=0.1)
        memory = psutil.virtual_memory()
        
        health = {
            "status": "healthy",
            "uptime_seconds": int(time.time() - self.start_time),
            "cpu_percent": cpu_percent,
            "memory_percent": memory.percent,
            "memory_available_gb": memory.available / (1024**3),
            "gpu_available": torch.cuda.is_available(),
        }
        
        if torch.cuda.is_available():
            health["gpu_count"] = torch.cuda.device_count()
            health["gpu_devices"] = [
                {
                    "id": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_allocated_gb": torch.cuda.memory_allocated(i) / (1024**3),
                    "memory_reserved_gb": torch.cuda.memory_reserved(i) / (1024**3),
                }
                for i in range(torch.cuda.device_count())
            ]
        
        # Determine overall health
        if cpu_percent > 90 or memory.percent > 90:
            health["status"] = "degraded"
        
        return health


# Global metrics collector instance
metrics_collector = MetricsCollector()
