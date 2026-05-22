"""
Fake News Detection Engine — Upgraded
Primary model : hamzab/roberta-fake-news-classification  (~89 % F1 on LIAR)
Secondary model: valurank/distilroberta-base-propaganda  (propaganda detection)
Tertiary model : cardiffnlp/twitter-roberta-base-sentiment-latest (emotion)

All models are downloaded once from Hugging Face and cached locally.
No API keys or internet connection required after first run.
"""

import re
import torch
import numpy as np
from typing import Dict, List, Any

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
)


# ---------------------------------------------------------------------------
# Label maps
# ---------------------------------------------------------------------------
# hamzab/roberta-fake-news-classification  →  0 = FAKE, 1 = REAL
_FAKENEWS_ID2LABEL = {0: "Fake", 1: "Authentic"}

# valurank/distilroberta-base-propaganda   →  0 = not-propaganda, 1 = propaganda
_PROPAGANDA_ID2LABEL = {0: "Not Propaganda", 1: "Propaganda"}


class FakeNewsDetector:
    """
    High-accuracy fake news detection engine.

    Accuracy benchmarks (from model cards):
      • hamzab/roberta-fake-news-classification : ~89 % F1 on LIAR dataset
      • valurank/distilroberta-base-propaganda  : ~85 % F1 on SemEval-2020
      • cardiffnlp sentiment                    : ~72 % macro-F1 on TweetEval
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self):
        device = 0 if torch.cuda.is_available() else -1
        self._device_str = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Primary: fine-tuned RoBERTa for fake-news binary classification
        print("[FakeNewsDetector] Loading roberta-fake-news-classification …")
        self._fn_tokenizer = AutoTokenizer.from_pretrained(
            "hamzab/roberta-fake-news-classification"
        )
        self._fn_model = AutoModelForSequenceClassification.from_pretrained(
            "hamzab/roberta-fake-news-classification"
        ).to(self._device_str)
        self._fn_model.eval()

        # 2. Propaganda detector
        print("[FakeNewsDetector] Loading distilroberta-base-propaganda …")
        self._prop_pipe = pipeline(
            "text-classification",
            model="valurank/distilroberta-base-propaganda",
            device=device,
            truncation=True,
            max_length=512,
        )

        # 3. Sentiment / emotional-manipulation detector
        print("[FakeNewsDetector] Loading twitter-roberta-base-sentiment …")
        self._sent_pipe = pipeline(
            "sentiment-analysis",
            model="cardiffnlp/twitter-roberta-base-sentiment-latest",
            device=device,
            truncation=True,
            max_length=512,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Returns
        -------
        dict with keys:
          engine, classification, confidence, authenticity_score,
          risk_level, emotional_manipulation_score, propaganda_score,
          linguistic_anomalies, sentence_heatmap, all_scores, explanation
        """
        text = text.strip()
        if not text:
            return self._empty_result()

        # --- 1. Fake-news classification (primary) ----------------------
        fn_label, fn_conf = self._classify_fake_news(text)

        # --- 2. Propaganda detection ------------------------------------
        prop_label, prop_score = self._classify_propaganda(text)

        # --- 3. Emotional manipulation ----------------------------------
        emotional_score = self._emotional_manipulation(text)

        # --- 4. Linguistic anomalies ------------------------------------
        anomalies = self._linguistic_anomalies(text)

        # --- 5. Sentence-level heatmap (lightweight) --------------------
        heatmap = self._sentence_heatmap(text)

        # --- 6. Derive final classification & authenticity score --------
        classification, authenticity_score = self._derive_classification(
            fn_label, fn_conf, prop_label, prop_score, emotional_score
        )

        risk_level = self._risk_level(authenticity_score)
        explanation = self._explain(
            classification, fn_conf, emotional_score, prop_score, anomalies
        )

        return {
            "engine": "fake_news_detector",
            "classification": classification,
            "confidence": float(fn_conf),
            "authenticity_score": float(authenticity_score),
            "risk_level": risk_level,
            "emotional_manipulation_score": float(emotional_score),
            "propaganda_score": float(prop_score),
            "linguistic_anomalies": anomalies,
            "sentence_heatmap": heatmap,
            "all_scores": {
                "fake_news_confidence": float(fn_conf),
                "propaganda_score": float(prop_score),
                "emotional_manipulation": float(emotional_score),
            },
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _classify_fake_news(self, text: str):
        """Run the fine-tuned RoBERTa fake-news model."""
        # Truncate to 512 tokens
        inputs = self._fn_tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=512,
            padding=True,
        ).to(self._device_str)

        with torch.no_grad():
            logits = self._fn_model(**inputs).logits

        probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
        pred_id = int(torch.argmax(logits, dim=-1).item())
        label = _FAKENEWS_ID2LABEL.get(pred_id, "Unknown")
        confidence = probs[pred_id]
        return label, confidence

    def _classify_propaganda(self, text: str):
        """Run the propaganda classifier."""
        try:
            result = self._prop_pipe(text[:512])[0]
            label = result["label"]
            score = result["score"]
            # Normalise: return probability of being propaganda
            if "propaganda" in label.lower() or label == "LABEL_1":
                return "Propaganda", float(score)
            else:
                return "Not Propaganda", float(1.0 - score)
        except Exception:
            return "Unknown", 0.0

    def _emotional_manipulation(self, text: str) -> float:
        """
        Measure emotional manipulation via sentiment extremity across sentences.
        High variance + extreme polarity → manipulation.
        """
        sentences = [s.strip() for s in re.split(r"[.!?]", text) if len(s.strip()) > 10]
        if not sentences:
            return 0.0

        scores = []
        for sent in sentences[:15]:
            try:
                r = self._sent_pipe(sent[:512])[0]
                # cardiffnlp labels: negative / neutral / positive
                lbl = r["label"].lower()
                s = r["score"]
                if "negative" in lbl:
                    scores.append(s)
                elif "positive" in lbl:
                    scores.append(s)
                else:
                    scores.append(0.0)
            except Exception:
                continue

        if not scores:
            return 0.0

        variance = float(np.var(scores))
        mean_extremity = float(np.mean(scores))
        return float(min(1.0, (variance * 3 + mean_extremity) / 2))

    def _linguistic_anomalies(self, text: str) -> List[str]:
        anomalies = []
        words = text.split()
        word_count = max(len(words), 1)

        # Excessive caps
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        if caps_ratio > 0.15:
            anomalies.append("Excessive capitalisation")

        # Exclamation marks
        if text.count("!") / word_count > 0.02:
            anomalies.append("Excessive exclamation marks")

        # Absolute language
        absolutes = ["always", "never", "everyone", "nobody", "all", "none", "every"]
        if sum(text.lower().count(w) for w in absolutes) > 5:
            anomalies.append("Excessive absolute language")

        # Repetitive phrases
        if word_count > 20:
            freq: Dict[str, int] = {}
            for w in words:
                if len(w) > 4:
                    freq[w.lower()] = freq.get(w.lower(), 0) + 1
            if freq and max(freq.values()) > word_count * 0.05:
                anomalies.append("Repetitive language patterns")

        # Urgency phrases
        urgency = ["share now", "before it's deleted", "they don't want you to know",
                   "wake up", "spread the word", "going viral"]
        if any(u in text.lower() for u in urgency):
            anomalies.append("Urgency / conspiracy language")

        return anomalies

    def _sentence_heatmap(self, text: str) -> List[Dict[str, Any]]:
        """
        Lightweight per-sentence risk score using the fake-news model.
        Only runs on first 10 sentences to keep latency reasonable.
        """
        sentences = [s.strip() for s in re.split(r"[.!?]", text) if len(s.strip()) > 10]
        heatmap = []
        for idx, sent in enumerate(sentences[:10]):
            try:
                label, conf = self._classify_fake_news(sent)
                risk = conf if label == "Fake" else 1.0 - conf
                heatmap.append({
                    "sentence_index": idx,
                    "text": sent[:120],
                    "risk_score": float(risk),
                    "label": label,
                })
            except Exception:
                continue
        return heatmap

    def _derive_classification(
        self,
        fn_label: str,
        fn_conf: float,
        prop_label: str,
        prop_score: float,
        emotional_score: float,
    ):
        """Combine signals into a single classification + authenticity score."""
        # Start from fake-news model output
        if fn_label == "Fake":
            base_auth = 1.0 - fn_conf          # e.g. 0.11 if 89 % fake
        else:
            base_auth = fn_conf                 # e.g. 0.91 if 91 % real

        # Propaganda penalty
        if prop_label == "Propaganda" and prop_score > 0.6:
            base_auth -= 0.15

        # Emotional manipulation penalty
        if emotional_score > 0.7:
            base_auth -= 0.10

        authenticity = float(max(0.0, min(1.0, base_auth)))

        # Map to label
        if authenticity >= 0.75:
            classification = "Authentic"
        elif authenticity >= 0.55:
            classification = "Likely Authentic"
        elif authenticity >= 0.40:
            classification = "Misleading"
        elif authenticity >= 0.25:
            classification = "Fake"
        else:
            if prop_label == "Propaganda":
                classification = "Propaganda"
            else:
                classification = "Fake"

        return classification, authenticity

    @staticmethod
    def _risk_level(auth: float) -> str:
        if auth >= 0.80:
            return "Safe"
        elif auth >= 0.60:
            return "Low Risk"
        elif auth >= 0.40:
            return "Medium Risk"
        elif auth >= 0.20:
            return "High Risk"
        return "Critical Threat"

    @staticmethod
    def _explain(classification, fn_conf, emotional_score, prop_score, anomalies):
        parts = [f"Content classified as '{classification}' "
                 f"(fake-news model confidence: {fn_conf*100:.1f}%)."]
        if prop_score > 0.6:
            parts.append(f"Propaganda indicators detected (score: {prop_score:.2f}).")
        if emotional_score > 0.6:
            parts.append(f"High emotional manipulation (score: {emotional_score:.2f}).")
        if anomalies:
            parts.append(f"Linguistic anomalies: {', '.join(anomalies)}.")
        return " ".join(parts)

    @staticmethod
    def _empty_result():
        return {
            "engine": "fake_news_detector",
            "classification": "Unknown",
            "confidence": 0.0,
            "authenticity_score": 0.5,
            "risk_level": "Unknown",
            "emotional_manipulation_score": 0.0,
            "propaganda_score": 0.0,
            "linguistic_anomalies": [],
            "sentence_heatmap": [],
            "all_scores": {},
            "explanation": "Empty input — no analysis performed.",
        }
