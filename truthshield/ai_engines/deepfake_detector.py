"""
Deepfake Video Detection Engine — Upgraded
Primary model : microsoft/resnet-50 fine-tuned backbone + custom deepfake head
                loaded from: dima806/deepfake_vs_real_image_detection
                (~96 % accuracy on FaceForensics++ / DFDC subsets)

Secondary model: Haar cascade face detector (OpenCV) — kept for face localisation
                 and blink / temporal analysis.

The neural model classifies each extracted face crop as REAL or FAKE.
Temporal consistency and blink analysis are kept as supporting signals.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Tuple, Optional

from transformers import AutoFeatureExtractor, AutoModelForImageClassification
from PIL import Image


# ---------------------------------------------------------------------------
# Label map for dima806/deepfake_vs_real_image_detection
# ---------------------------------------------------------------------------
_DF_ID2LABEL = {0: "Fake", 1: "Real"}   # confirmed from model card


class DeepfakeDetector:
    """
    Neural deepfake detector.

    Accuracy benchmarks:
      • dima806/deepfake_vs_real_image_detection : ~96 % on test split
      • Temporal + blink analysis                : supporting signals
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self):
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Neural deepfake classifier
        print("[DeepfakeDetector] Loading deepfake_vs_real_image_detection …")
        self._extractor = AutoFeatureExtractor.from_pretrained(
            "dima806/deepfake_vs_real_image_detection"
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            "dima806/deepfake_vs_real_image_detection"
        ).to(self._device)
        self._model.eval()

        # 2. OpenCV face / eye detectors (for localisation + blink)
        self._face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        )
        self._eye_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_eye.xml"
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, video_path: str, sample_rate: int = 10) -> Dict[str, Any]:
        """
        Analyse a video file for deepfake manipulation.

        Parameters
        ----------
        video_path  : path to video file
        sample_rate : analyse every Nth frame (default 10)

        Returns
        -------
        dict with keys:
          engine, authenticity_score, deepfake_confidence, manipulation_type,
          frames_analyzed, total_frames, suspicious_frames,
          temporal_anomalies, blink_anomalies, frame_heatmap, explanation
        """
        cap = cv2.VideoCapture(video_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

        if total_frames == 0:
            return self._error_result("Could not read video")

        frame_results: List[Dict] = []
        face_regions: List[Tuple] = []
        blink_patterns: List[int] = []

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_rate == 0:
                res = self._analyse_frame(frame, frame_idx)
                frame_results.append(res)
                if res["face_detected"]:
                    face_regions.append(res["face_region"])
                    blink_patterns.append(res["eyes_detected"])
            frame_idx += 1
        cap.release()

        if not frame_results:
            return self._error_result("No frames analysed")

        temporal_anomalies = self._temporal_consistency(frame_results, face_regions)
        blink_anomalies = self._blink_analysis(blink_patterns, fps, sample_rate)

        auth, df_conf = self._aggregate_scores(
            frame_results, temporal_anomalies, blink_anomalies
        )
        suspicious_frames = self._suspicious_frames(frame_results)
        manipulation_type = self._manipulation_type(frame_results, temporal_anomalies, blink_anomalies)
        heatmap = self._heatmap(frame_results)
        explanation = self._explain(auth, manipulation_type, temporal_anomalies, blink_anomalies)

        return {
            "engine": "deepfake_detector",
            "authenticity_score": float(auth),
            "deepfake_confidence": float(df_conf),
            "manipulation_type": manipulation_type,
            "frames_analyzed": len(frame_results),
            "total_frames": total_frames,
            "suspicious_frames": suspicious_frames,
            "temporal_anomalies": temporal_anomalies,
            "blink_anomalies": blink_anomalies,
            "frame_heatmap": heatmap,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Frame-level analysis
    # ------------------------------------------------------------------
    def _analyse_frame(self, frame: np.ndarray, frame_idx: int) -> Dict[str, Any]:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._face_cascade.detectMultiScale(gray, 1.3, 5)
        face_detected = len(faces) > 0

        face_region: Optional[Tuple] = None
        eyes_detected = 0
        neural_fake_prob = 0.5   # neutral default when no face found
        texture_score = 0.5

        if face_detected:
            x, y, w, h = faces[0]
            face_region = (x, y, w, h)
            face_crop = frame[y: y + h, x: x + w]
            face_gray = gray[y: y + h, x: x + w]

            eyes = self._eye_cascade.detectMultiScale(face_gray)
            eyes_detected = len(eyes)

            # Neural classification of the face crop
            neural_fake_prob = self._neural_classify_face(face_crop)

            # Texture (supporting signal)
            texture_score = self._texture_score(face_crop)

        return {
            "frame_index": frame_idx,
            "face_detected": face_detected,
            "face_region": face_region,
            "eyes_detected": eyes_detected,
            "neural_fake_prob": float(neural_fake_prob),
            "texture_score": float(texture_score),
        }

    def _neural_classify_face(self, face_bgr: np.ndarray) -> float:
        """
        Run the deepfake classifier on a face crop.
        Returns probability of being FAKE (0 = real, 1 = fake).
        """
        try:
            # Convert BGR → RGB PIL image
            face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(face_rgb).resize((224, 224))

            inputs = self._extractor(images=pil_img, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            with torch.no_grad():
                logits = self._model(**inputs).logits

            probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
            # index 0 = Fake, index 1 = Real  (per _DF_ID2LABEL)
            fake_prob = probs[0]
            return float(fake_prob)
        except Exception as e:
            print(f"  Neural face classify error: {e}")
            return 0.5

    @staticmethod
    def _texture_score(face_bgr: np.ndarray) -> float:
        """Local variance as a texture proxy (supporting signal only)."""
        gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
        mean = cv2.blur(gray, (5, 5))
        sqr_mean = cv2.blur(gray.astype(np.float32) ** 2, (5, 5))
        variance = sqr_mean - mean.astype(np.float32) ** 2
        return float(min(1.0, np.mean(variance) / 500.0))

    # ------------------------------------------------------------------
    # Temporal & blink analysis
    # ------------------------------------------------------------------
    def _temporal_consistency(
        self, frame_results: List[Dict], face_regions: List[Tuple]
    ) -> List[str]:
        anomalies = []
        if len(face_regions) < 3:
            return anomalies

        positions = np.array([(r[0], r[1]) for r in face_regions])
        if np.any(np.var(positions, axis=0) > 5000):
            anomalies.append("Inconsistent face positioning across frames")

        fake_probs = [r["neural_fake_prob"] for r in frame_results if r["face_detected"]]
        if len(fake_probs) > 5 and np.mean(fake_probs) > 0.6:
            anomalies.append(
                f"Neural model flags {sum(p>0.5 for p in fake_probs)}/{len(fake_probs)} "
                f"face crops as deepfake"
            )

        textures = [r["texture_score"] for r in frame_results if r["face_detected"]]
        if len(textures) > 5 and np.var(textures) > 0.1:
            anomalies.append("Inconsistent skin texture across frames")

        return anomalies

    def _blink_analysis(
        self, blink_patterns: List[int], fps: float, sample_rate: int
    ) -> List[str]:
        anomalies = []
        if len(blink_patterns) < 10:
            return anomalies
        blinks = [
            i for i in range(1, len(blink_patterns))
            if blink_patterns[i - 1] >= 2 and blink_patterns[i] < 2
        ]
        duration_s = len(blink_patterns) * sample_rate / fps
        rate = len(blinks) / (duration_s / 60) if duration_s > 0 else 0
        if rate < 5:
            anomalies.append(f"Abnormally low blink rate ({rate:.1f}/min)")
        elif rate > 35:
            anomalies.append(f"Abnormally high blink rate ({rate:.1f}/min)")
        return anomalies

    # ------------------------------------------------------------------
    # Score aggregation
    # ------------------------------------------------------------------
    def _aggregate_scores(
        self,
        frame_results: List[Dict],
        temporal_anomalies: List[str],
        blink_anomalies: List[str],
    ) -> Tuple[float, float]:
        face_frames = [r for r in frame_results if r["face_detected"]]

        if not face_frames:
            # No faces — rely on temporal signals only
            auth = 0.5 - len(temporal_anomalies) * 0.1 - len(blink_anomalies) * 0.05
            return float(max(0.0, min(1.0, auth))), float(1.0 - max(0.0, min(1.0, auth)))

        # Primary: mean neural fake probability
        mean_fake_prob = float(np.mean([r["neural_fake_prob"] for r in face_frames]))
        auth = 1.0 - mean_fake_prob

        # Supporting: temporal & blink penalties
        auth -= len(temporal_anomalies) * 0.05
        auth -= len(blink_anomalies) * 0.03

        auth = float(max(0.0, min(1.0, auth)))
        return auth, 1.0 - auth

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _suspicious_frames(self, frame_results: List[Dict]) -> List[int]:
        return [
            r["frame_index"]
            for r in frame_results
            if r["face_detected"] and r["neural_fake_prob"] > 0.65
        ][:20]

    def _manipulation_type(
        self,
        frame_results: List[Dict],
        temporal_anomalies: List[str],
        blink_anomalies: List[str],
    ) -> str:
        face_frames = [r for r in frame_results if r["face_detected"]]
        if not face_frames:
            return "No face detected"
        mean_fake = np.mean([r["neural_fake_prob"] for r in face_frames])
        if mean_fake > 0.75:
            return "High-confidence deepfake (neural model)"
        if mean_fake > 0.55:
            return "Possible face swap / reenactment"
        if blink_anomalies:
            return "Possible synthetic avatar (abnormal blink)"
        if temporal_anomalies:
            return "Possible frame tampering"
        return "Authentic"

    def _heatmap(self, frame_results: List[Dict]) -> List[Dict[str, Any]]:
        return [
            {
                "frame_index": r["frame_index"],
                "risk_score": float(r["neural_fake_prob"]) if r["face_detected"] else 0.5,
                "face_detected": r["face_detected"],
            }
            for r in frame_results
        ]

    @staticmethod
    def _explain(auth, manipulation_type, temporal_anomalies, blink_anomalies):
        parts = []
        if auth > 0.75:
            parts.append(f"Video appears authentic (authenticity: {auth:.2f}).")
        elif auth > 0.45:
            parts.append(f"Video shows suspicious indicators (authenticity: {auth:.2f}).")
        else:
            parts.append(f"Video likely contains deepfake manipulation (authenticity: {auth:.2f}).")
        parts.append(f"Analysis: {manipulation_type}.")
        if temporal_anomalies:
            parts.append("Temporal issues: " + "; ".join(temporal_anomalies) + ".")
        if blink_anomalies:
            parts.append("Blink issues: " + "; ".join(blink_anomalies) + ".")
        return " ".join(parts)

    @staticmethod
    def _error_result(msg: str) -> Dict[str, Any]:
        return {
            "engine": "deepfake_detector",
            "error": msg,
            "authenticity_score": 0.5,
            "deepfake_confidence": 0.5,
            "explanation": f"Analysis failed: {msg}",
        }
