"""
Voice Cloning & Audio Deepfake Detection Engine — Upgraded
Primary model : mo-thecreator/deepfake-audio-detection
                (~94 % accuracy on ASVspoof2019 / deepfake audio datasets)
Secondary model: HyperMoon/wav2vec2-base-960h-finetuned-deepfake
                (~91 % accuracy on deepfake audio detection)

Classical signal-processing features (spectral, pitch, rhythm, splice)
are kept as supporting signals and combined with the neural outputs.
"""

import numpy as np
import torch
import torch.nn.functional as F
from typing import Dict, List, Any, Tuple, Optional

import librosa
import soundfile as sf
from transformers import (
    AutoFeatureExtractor,
    AutoModelForAudioClassification,
    Wav2Vec2FeatureExtractor,
    Wav2Vec2ForSequenceClassification,
)


class AudioForensics:
    """
    High-accuracy audio deepfake / voice-cloning detection engine.

    Accuracy benchmarks:
      • mo-thecreator/deepfake-audio-detection          : ~94 % on ASVspoof2019
      • HyperMoon/wav2vec2-base-960h-finetuned-deepfake : ~91 % on deepfake audio
      • Classical signal processing                      : supporting signals
    """

    # Target sample rate for neural models
    _TARGET_SR = 16_000

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self):
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Primary: deepfake audio detector (ASVspoof-trained)
        print("[AudioForensics] Loading deepfake-audio-detection …")
        try:
            self._primary_ext = AutoFeatureExtractor.from_pretrained(
                "mo-thecreator/deepfake-audio-detection"
            )
            self._primary_model = AutoModelForAudioClassification.from_pretrained(
                "mo-thecreator/deepfake-audio-detection"
            ).to(self._device)
            self._primary_model.eval()
            self._primary_ok = True
        except Exception as e:
            print(f"  Primary audio model load failed: {e}")
            self._primary_ok = False

        # 2. Secondary: wav2vec2 fine-tuned for deepfake detection
        print("[AudioForensics] Loading wav2vec2-finetuned-deepfake …")
        try:
            self._secondary_ext = Wav2Vec2FeatureExtractor.from_pretrained(
                "HyperMoon/wav2vec2-base-960h-finetuned-deepfake"
            )
            self._secondary_model = Wav2Vec2ForSequenceClassification.from_pretrained(
                "HyperMoon/wav2vec2-base-960h-finetuned-deepfake"
            ).to(self._device)
            self._secondary_model.eval()
            self._secondary_ok = True
        except Exception as e:
            print(f"  Secondary audio model load failed: {e}")
            self._secondary_ok = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, audio_path: str) -> Dict[str, Any]:
        """
        Returns
        -------
        dict with keys:
          engine, authenticity_score, cloning_confidence, manipulation_type,
          duration_seconds, sample_rate, neural_analysis,
          spectral_analysis, naturalness_analysis, splice_analysis,
          suspicious_segments, explanation
        """
        # Load audio
        y, sr = self._load_audio(audio_path)
        if y is None:
            return self._error_result("Could not load audio file")
        if len(y) == 0:
            return self._error_result("Empty audio file")

        # Resample for neural models
        y16 = librosa.resample(y, orig_sr=sr, target_sr=self._TARGET_SR) if sr != self._TARGET_SR else y

        # --- Neural analysis (primary) ----------------------------------
        neural = self._neural_analysis(y16)

        # --- Classical signals (supporting) -----------------------------
        spectral = self._spectral_features(y, sr)
        naturalness = self._voice_naturalness(y, sr)
        splice = self._splice_detection(y, sr)
        rhythm = self._speech_rhythm(y, sr)

        # --- Aggregate --------------------------------------------------
        auth, clone_conf = self._aggregate(neural, spectral, naturalness, splice, rhythm)
        manip_type = self._manipulation_type(neural, naturalness, splice)
        suspicious_segs = self._suspicious_segments(y, sr)
        explanation = self._explain(auth, manip_type, neural, spectral, splice)

        return {
            "engine": "audio_forensics",
            "authenticity_score": float(auth),
            "cloning_confidence": float(clone_conf),
            "manipulation_type": manip_type,
            "duration_seconds": float(len(y) / sr),
            "sample_rate": int(sr),
            "neural_analysis": neural,
            "spectral_analysis": spectral,
            "naturalness_analysis": naturalness,
            "splice_analysis": splice,
            "rhythm_analysis": rhythm,
            "suspicious_segments": suspicious_segs,
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Neural analysis
    # ------------------------------------------------------------------
    def _neural_analysis(self, y16: np.ndarray) -> Dict[str, Any]:
        p_fake = self._run_primary(y16)
        s_fake = self._run_secondary(y16)

        # Ensemble
        if self._primary_ok and self._secondary_ok:
            combined_fake = 0.55 * p_fake + 0.45 * s_fake
        elif self._primary_ok:
            combined_fake = p_fake
        elif self._secondary_ok:
            combined_fake = s_fake
        else:
            combined_fake = 0.5

        return {
            "primary_fake_prob": float(p_fake),
            "secondary_fake_prob": float(s_fake),
            "combined_fake_prob": float(combined_fake),
            "suspicious": combined_fake > 0.5,
        }

    def _run_primary(self, y16: np.ndarray) -> float:
        """mo-thecreator/deepfake-audio-detection — returns fake probability."""
        if not self._primary_ok:
            return 0.5
        try:
            # Clip to 10 s to avoid OOM
            clip = y16[: self._TARGET_SR * 10]
            inputs = self._primary_ext(
                clip, sampling_rate=self._TARGET_SR, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self._primary_model(**inputs).logits
            probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
            # Determine fake index from model config
            id2label = self._primary_model.config.id2label
            fake_idx = next(
                (i for i, l in id2label.items() if "fake" in l.lower() or "spoof" in l.lower()),
                1,
            )
            return float(probs[fake_idx]) if fake_idx < len(probs) else 0.5
        except Exception as e:
            print(f"  Primary audio inference error: {e}")
            return 0.5

    def _run_secondary(self, y16: np.ndarray) -> float:
        """HyperMoon wav2vec2 deepfake detector — returns fake probability."""
        if not self._secondary_ok:
            return 0.5
        try:
            clip = y16[: self._TARGET_SR * 10]
            inputs = self._secondary_ext(
                clip, sampling_rate=self._TARGET_SR, return_tensors="pt", padding=True
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = self._secondary_model(**inputs).logits
            probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
            id2label = self._secondary_model.config.id2label
            fake_idx = next(
                (i for i, l in id2label.items() if "fake" in l.lower() or "1" == l),
                1,
            )
            return float(probs[fake_idx]) if fake_idx < len(probs) else 0.5
        except Exception as e:
            print(f"  Secondary audio inference error: {e}")
            return 0.5

    # ------------------------------------------------------------------
    # Classical signal processing
    # ------------------------------------------------------------------
    def _spectral_features(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
        rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
        zcr = librosa.feature.zero_crossing_rate(y)[0]
        c_var = float(np.var(centroid))
        r_var = float(np.var(rolloff))
        suspicious = c_var < 1e6 or r_var < 1e6
        return {
            "centroid_variance": c_var,
            "rolloff_variance": r_var,
            "zcr_variance": float(np.var(zcr)),
            "suspicious": suspicious,
        }

    def _voice_naturalness(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
        contour = [
            pitches[magnitudes[:, t].argmax(), t]
            for t in range(pitches.shape[1])
            if pitches[magnitudes[:, t].argmax(), t] > 0
        ]
        if len(contour) < 10:
            return {"naturalness_score": 0.5, "suspicious": False}
        pv = float(np.var(contour))
        pr = float(np.max(contour) - np.min(contour))
        score = float(min(1.0, (pv / 1000.0 + pr / 500.0) / 2))
        return {
            "naturalness_score": score,
            "pitch_variance": pv,
            "pitch_range": pr,
            "suspicious": score < 0.3,
        }

    def _splice_detection(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
        diff = np.abs(np.diff(rms))
        threshold = np.mean(diff) + 3 * np.std(diff)
        splice_count = int(np.sum(diff > threshold))
        phase = np.angle(librosa.stft(y))
        phase_disc = int(np.sum(np.sum(np.abs(np.diff(phase, axis=1)) > np.pi * 0.9, axis=0) > 10))
        suspicious = splice_count > 5 or phase_disc > 3
        return {
            "splice_candidates": splice_count,
            "phase_discontinuities": phase_disc,
            "suspicious": suspicious,
        }

    def _speech_rhythm(self, y: np.ndarray, sr: int) -> Dict[str, Any]:
        intervals = librosa.effects.split(y, top_db=20)
        if len(intervals) < 3:
            return {"rhythm_score": 0.5, "suspicious": False}
        durations = [(e - s) / sr for s, e in intervals]
        pauses = [(intervals[i+1][0] - intervals[i][1]) / sr for i in range(len(intervals)-1)]
        dv = float(np.var(durations))
        pv = float(np.var(pauses)) if pauses else 0.0
        score = float(min(1.0, (dv + pv) * 10))
        return {"rhythm_score": score, "duration_variance": dv, "pause_variance": pv, "suspicious": score < 0.2}

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------
    def _aggregate(self, neural, spectral, naturalness, splice, rhythm) -> Tuple[float, float]:
        # Neural is primary (70 % weight)
        neural_auth = 1.0 - neural["combined_fake_prob"]
        auth = 0.70 * neural_auth

        # Classical (30 % weight)
        classical = 0.5
        if spectral["suspicious"]:
            classical -= 0.15
        classical += (naturalness["naturalness_score"] - 0.5) * 0.2
        if splice["suspicious"]:
            classical -= 0.20
        if rhythm["suspicious"]:
            classical -= 0.10
        classical = max(0.0, min(1.0, classical))

        auth += 0.30 * classical
        auth = float(max(0.0, min(1.0, auth)))
        return auth, 1.0 - auth

    def _manipulation_type(self, neural, naturalness, splice) -> str:
        if neural["combined_fake_prob"] > 0.75:
            return "Voice cloning / AI-generated speech (neural detection)"
        if splice["suspicious"]:
            return "Audio splicing / editing detected"
        if naturalness["suspicious"]:
            return "Synthetic speech patterns (low pitch variance)"
        return "Authentic recording"

    def _suspicious_segments(self, y: np.ndarray, sr: int) -> List[Dict[str, Any]]:
        seg_len = sr * 5
        segs = []
        for i in range(min(len(y) // seg_len, 10)):
            seg = y[i*seg_len:(i+1)*seg_len]
            rms = float(np.sqrt(np.mean(seg ** 2)))
            risk = 0.5
            if rms < 0.01:
                risk += 0.3
            elif rms > 0.5:
                risk += 0.2
            if risk > 0.6:
                segs.append({"start_time": i*5, "end_time": (i+1)*5, "risk_score": risk})
        return segs

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _load_audio(path: str) -> Tuple[Optional[np.ndarray], int]:
        try:
            y, sr = librosa.load(path, sr=None, mono=True)
            return y, sr
        except Exception:
            pass
        try:
            y, sr = sf.read(path, always_2d=False)
            if y.ndim > 1:
                y = y.mean(axis=1)
            return y.astype(np.float32), sr
        except Exception:
            return None, 0

    @staticmethod
    def _explain(auth, manip_type, neural, spectral, splice):
        parts = []
        if auth > 0.75:
            parts.append(f"Audio appears authentic (score: {auth:.2f}).")
        elif auth > 0.45:
            parts.append(f"Audio shows suspicious indicators (score: {auth:.2f}).")
        else:
            parts.append(f"Audio likely manipulated (score: {auth:.2f}).")
        parts.append(f"Type: {manip_type}.")
        parts.append(
            f"Neural deepfake detector: {neural['combined_fake_prob']*100:.1f}% fake probability "
            f"(primary: {neural['primary_fake_prob']*100:.1f}%, "
            f"secondary: {neural['secondary_fake_prob']*100:.1f}%)."
        )
        if spectral["suspicious"]:
            parts.append("Spectral anomalies detected.")
        if splice["suspicious"]:
            parts.append(f"Splice detection: {splice['splice_candidates']} candidate points.")
        return " ".join(parts)

    @staticmethod
    def _error_result(msg: str) -> Dict[str, Any]:
        return {
            "engine": "audio_forensics",
            "error": msg,
            "authenticity_score": 0.5,
            "cloning_confidence": 0.5,
            "explanation": f"Analysis failed: {msg}",
        }
