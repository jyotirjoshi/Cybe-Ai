from celery import Celery

celery_app = Celery(
    "truthshield",
    broker="redis://localhost:6379/0",
)

celery_app.conf.task_routes = {
    "truthshield.tasks.ai_tasks.*": {"queue": "ai_tasks"}
}
