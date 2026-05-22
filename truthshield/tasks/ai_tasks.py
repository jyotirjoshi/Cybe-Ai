"""
TruthShield AI Task Dispatcher
Routes uploaded content to the appropriate upgraded AI engines via Celery.
All legacy BART / GPT-2 globals have been removed — each engine now owns
its own model loading.
"""
import os
import uuid
import json
import numpy as np
from PIL import Image, ImageFilter, ImageChops
import librosa
import soundfile as sf
import cv2

from truthshield.tasks.celery_app import celery_app
from truthshield.common import db as db_module
from truthshield.common.models import AnalysisResult, Base

from truthshield.ai_engines.fake_news_detector import FakeNewsDetector
from truthshield.ai_engines.ai_text_detector import AITextDetector
from truthshield.ai_engines.deepfake_detector import DeepfakeDetector
from truthshield.ai_engines.image_forensics import ImageForensics
from truthshield.ai_engines.audio_forensics import AudioForensics
from truthshield.ai_engines.confidence_scorer import ConfidenceScorer
from truthshield.ai_engines.explainable_ai import ExplainableAI

# Ensure DB tables exist
Base.metadata.create_all(bind=db_module.engine)

# ---------------------------------------------------------------------------
# Lazy singletons — models are loaded once per worker process
# ---------------------------------------------------------------------------
_fake_news_detector = None
_ai_text_detector   = None
_deepfake_detector  = None
_image_forensics    = None
_audio_forensics    = None
_confidence_scorer  = None
_explainable_ai     = None


def get_fake_news_detector():
    global _fake_news_detector
    if _fake_news_detector is None:
        _fake_news_detector = FakeNewsDetector()
    return _fake_news_detector

def get_ai_text_detector():
    global _ai_text_detector
    if _ai_text_detector is None:
        _ai_text_detector = AITextDetector()
    return _ai_text_detector

def get_deepfake_detector():
    global _deepfake_detector
    if _deepfake_detector is None:
        _deepfake_detector = DeepfakeDetector()
    return _deepfake_detector

def get_image_forensics():
    global _image_forensics
    if _image_forensics is None:
        _image_forensics = ImageForensics()
    return _image_forensics

def get_audio_forensics():
    global _audio_forensics
    if _audio_forensics is None:
        _audio_forensics = AudioForensics()
    return _audio_forensics

def get_confidence_scorer():
    global _confidence_scorer
    if _confidence_scorer is None:
        _confidence_scorer = ConfidenceScorer()
    return _confidence_scorer

def get_explainable_ai():
    global _explainable_ai
    if _explainable_ai is None:
        _explainable_ai = ExplainableAI()
    return _explainable_ai


# ---------------------------------------------------------------------------
# Celery tasks
# ---------------------------------------------------------------------------

@celery_app.task(name="truthshield.tasks.ai_tasks.text_analysis")
def text_analysis(file_path, job_id=None):
    """Run both text engines (fake-news + AI-text) on a text file."""
    with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read()

    results = []

    try:
        results.append(get_fake_news_detector().analyze(text))
    except Exception as e:
        print(f"[text_analysis] FakeNewsDetector error: {e}")

    try:
        results.append(get_ai_text_detector().analyze(text))
    except Exception as e:
        print(f"[text_analysis] AITextDetector error: {e}")

    if not results:
        # Absolute last-resort fallback (no model required)
        word_count = len(text.split())
        results.append({
            "engine": "text_fallback",
            "authenticity_score": 0.5,
            "explanation": f"All engines failed. Word count: {word_count}.",
        })

    return results


@celery_app.task(name="truthshield.tasks.ai_tasks.image_analysis")
def image_analysis(file_path, job_id=None):
    """Run the neural image forensics engine."""
    results = []

    try:
        results.append(get_image_forensics().analyze(file_path))
    except Exception as e:
        print(f"[image_analysis] ImageForensics error: {e}")

    if not results:
        # Minimal fallback
        try:
            img = Image.open(file_path).convert("RGB")
            arr = np.array(img).astype(float)
            noise = float(np.std(arr))
            score = max(0.0, min(1.0, 1.0 - noise / 100.0))
            results.append({
                "engine": "image_fallback",
                "authenticity_score": score,
                "explanation": "Noise-variance fallback (neural engine unavailable).",
            })
        except Exception as e2:
            results.append({
                "engine": "image_fallback",
                "authenticity_score": 0.5,
                "explanation": f"Image analysis failed: {e2}",
            })

    return results


@celery_app.task(name="truthshield.tasks.ai_tasks.video_analysis")
def video_analysis(file_path, job_id=None):
    """Run the neural deepfake detector on a video file."""
    results = []

    try:
        results.append(get_deepfake_detector().analyze(file_path, sample_rate=10))
    except Exception as e:
        print(f"[video_analysis] DeepfakeDetector error: {e}")

    if not results:
        # Minimal fallback: sample frames and run image analysis
        try:
            cap = cv2.VideoCapture(file_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            scores = []
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if idx % max(1, frame_count // 5) == 0:
                    tmp = f"/tmp/{uuid.uuid4().hex}.jpg"
                    cv2.imwrite(tmp, frame)
                    res = image_analysis(tmp)
                    if res:
                        scores.append(res[0].get("authenticity_score", 0.5))
                    try:
                        os.remove(tmp)
                    except Exception:
                        pass
                idx += 1
            cap.release()
            avg = float(np.mean(scores)) if scores else 0.5
            results.append({
                "engine": "video_fallback",
                "authenticity_score": avg,
                "explanation": "Frame-sampling fallback (neural engine unavailable).",
            })
        except Exception as e2:
            results.append({
                "engine": "video_fallback",
                "authenticity_score": 0.5,
                "explanation": f"Video analysis failed: {e2}",
            })

    return results


@celery_app.task(name="truthshield.tasks.ai_tasks.audio_analysis")
def audio_analysis(file_path, job_id=None):
    """Run the neural audio forensics engine."""
    results = []

    try:
        results.append(get_audio_forensics().analyze(file_path))
    except Exception as e:
        print(f"[audio_analysis] AudioForensics error: {e}")

    if not results:
        # Minimal fallback
        try:
            y, sr = librosa.load(file_path, sr=None)
            var = float(np.var(librosa.feature.spectral_centroid(y=y, sr=sr)))
            score = max(0.0, min(1.0, 1.0 - var / 10000.0))
            results.append({
                "engine": "audio_fallback",
                "authenticity_score": score,
                "explanation": "Spectral-centroid fallback (neural engine unavailable).",
            })
        except Exception as e2:
            results.append({
                "engine": "audio_fallback",
                "authenticity_score": 0.5,
                "explanation": f"Audio analysis failed: {e2}",
            })

    return results


@celery_app.task(name="truthshield.tasks.ai_tasks.analyze_content")
def analyze_content(filepath, media_type, job_id=None):
    """
    Main orchestration task.
    Routes content → AI engines → ConfidenceScorer → ExplainableAI → DB.
    """
    job_id = job_id or uuid.uuid4().hex

    # Route to the correct engine task
    dispatch = {
        "text":  text_analysis,
        "image": image_analysis,
        "video": video_analysis,
        "audio": audio_analysis,
    }
    task_fn = dispatch.get(media_type, text_analysis)

    # Run via Celery group (single task here; extend for multi-engine parallelism)
    group_job = celery_app.Group([task_fn.s(filepath, job_id=job_id)])()
    nested = [r.get(timeout=300) for r in group_job.results]

    # Flatten
    engine_results = []
    for item in nested:
        if isinstance(item, list):
            engine_results.extend(item)
        else:
            engine_results.append(item)

    # Aggregate
    try:
        aggregated = get_confidence_scorer().aggregate_results(engine_results, media_type)
    except Exception as e:
        print(f"[analyze_content] ConfidenceScorer error: {e}")
        scores = [r.get("authenticity_score", 0.5) for r in engine_results if r]
        aggregated = {
            "aggregated_authenticity_score": float(np.mean(scores)) if scores else 0.5,
            "risk_level": "Unknown",
            "explanation": "Simple mean aggregation (scorer unavailable).",
        }

    # Explainability
    try:
        xai = get_explainable_ai().generate_explanation(engine_results, aggregated, media_type)
    except Exception as e:
        print(f"[analyze_content] ExplainableAI error: {e}")
        xai = {
            "summary": aggregated.get("explanation", "Analysis complete."),
            "detailed_reasoning": [],
            "visual_indicators": {},
            "confidence_breakdown": {},
            "threat_indicators": [],
            "recommendations": [],
        }

    final = {
        "job_id": job_id,
        "filename": os.path.basename(filepath),
        "media_type": media_type,
        "engine_results": engine_results,
        "aggregated_analysis": aggregated,
        "explainable_ai": xai,
    }

    # Persist
    session = db_module.SessionLocal()
    try:
        rec = AnalysisResult(
            job_id=job_id,
            filename=os.path.basename(filepath),
            media_type=media_type,
            result_json=json.dumps(final),
        )
        session.add(rec)
        session.commit()
    finally:
        session.close()

    return final

