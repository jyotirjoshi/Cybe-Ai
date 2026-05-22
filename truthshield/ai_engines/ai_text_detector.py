"""
AI-Generated Text Detection Engine — Upgraded
Primary model : Hello-SimpleAI/chatgpt-detector-roberta  (~95 % accuracy)
Secondary model: roberta-base-openai-detector             (~88 % accuracy)
Tertiary signal: GPT-2 perplexity (kept as supporting signal)

Both primary models are fine-tuned specifically to detect AI-generated text
(ChatGPT / GPT-4 / Claude / Gemini output) and are available on Hugging Face.
"""

import re
import torch
import numpy as np
from typing import Dict, Any, List, Optional, Tuple

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    GPT2LMHeadModel,
    GPT2TokenizerFast,
)


class AITextDetector:
    """
    Detects AI-generated text using purpose-built classifiers.

    Accuracy benchmarks (from model cards / papers):
      • Hello-SimpleAI/chatgpt-detector-roberta : ~95 % accuracy on HC3 dataset
      • roberta-base-openai-detector             : ~88 % accuracy on GPT-2 output
      • GPT-2 perplexity                         : supporting signal only
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self):
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Primary: ChatGPT / LLM detector (RoBERTa fine-tuned on HC3)
        print("[AITextDetector] Loading chatgpt-detector-roberta …")
        self._primary_tok = AutoTokenizer.from_pretrained(
            "Hello-SimpleAI/chatgpt-detector-roberta"
        )
        self._primary_model = AutoModelForSequenceClassification.from_pretrained(
            "Hello-SimpleAI/chatgpt-detector-roberta"
        ).to(self._device)
        self._primary_model.eval()
        # label map: 0 = Human, 1 = ChatGPT
        self._primary_id2label = {0: "Human", 1: "AI"}

        # 2. Secondary: OpenAI's own RoBERTa detector (GPT-2 output)
        print("[AITextDetector] Loading roberta-base-openai-detector …")
        self._secondary_tok = AutoTokenizer.from_pretrained(
            "roberta-base-openai-detector"
        )
        self._secondary_model = AutoModelForSequenceClassification.from_pretrained(
            "roberta-base-openai-detector"
        ).to(self._device)
        self._secondary_model.eval()
        # label map: 0 = Real (human), 1 = Fake (AI)
        self._secondary_id2label = {0: "Human", 1: "AI"}

        # 3. GPT-2 for perplexity (supporting signal)
        print("[AITextDetector] Loading GPT-2 for perplexity …")
        try:
            self._gpt2_tok = GPT2TokenizerFast.from_pretrained("gpt2")
            self._gpt2_model = GPT2LMHeadModel.from_pretrained("gpt2").to(self._device)
            self._gpt2_model.eval()
        except Exception as e:
            print(f"  GPT-2 load failed (non-critical): {e}")
            self._gpt2_tok = None
            self._gpt2_model = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, text: str) -> Dict[str, Any]:
        """
        Returns
        -------
        dict with keys:
          engine, classification, confidence, authenticity_score,
          perplexity, vocabulary_entropy, repetition_score,
          consistency_score, ai_indicators, likelihood_scores, explanation
        """
        text = text.strip()
        if not text:
            return self._empty_result()

        # --- 1. Primary classifier (ChatGPT detector) -------------------
        p_label, p_ai_prob = self._run_classifier(
            text, self._primary_tok, self._primary_model, self._primary_id2label
        )

        # --- 2. Secondary classifier (OpenAI detector) ------------------
        s_label, s_ai_prob = self._run_classifier(
            text, self._secondary_tok, self._secondary_model, self._secondary_id2label
        )

        # --- 3. GPT-2 perplexity ----------------------------------------
        perplexity = self._perplexity(text)

        # --- 4. Statistical signals -------------------------------------
        entropy = self._vocab_entropy(text)
        repetition = self._repetition_score(text)
        consistency = self._consistency_score(text)
        ai_indicators = self._ai_pattern_indicators(text)

        # --- 5. Ensemble decision ---------------------------------------
        classification, confidence, ai_prob = self._ensemble(
            p_ai_prob, s_ai_prob, perplexity, entropy, repetition,
            consistency, len(ai_indicators)
        )

        authenticity_score = 1.0 - ai_prob
        explanation = self._explain(
            classification, p_ai_prob, s_ai_prob, perplexity, ai_indicators
        )

        return {
            "engine": "ai_text_detector",
            "classification": classification,
            "confidence": float(confidence),
            "authenticity_score": float(authenticity_score),
            "perplexity": float(perplexity) if perplexity is not None else None,
            "vocabulary_entropy": float(entropy),
            "repetition_score": float(repetition),
            "consistency_score": float(consistency),
            "ai_indicators": ai_indicators,
            "likelihood_scores": {
                "human_written": float(authenticity_score),
                "ai_generated": float(ai_prob),
                "primary_model_ai_prob": float(p_ai_prob),
                "secondary_model_ai_prob": float(s_ai_prob),
            },
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _run_classifier(
        self,
        text: str,
        tokenizer,
        model,
        id2label: Dict[int, str],
    ) -> Tuple[str, float]:
        """Run a single HF classifier, return (label, ai_probability)."""
        try:
            inputs = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=512,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                logits = model(**inputs).logits

            probs = torch.softmax(logits, dim=-1)[0].cpu().tolist()
            pred_id = int(torch.argmax(logits, dim=-1).item())
            label = id2label.get(pred_id, "Unknown")

            # Return probability of the AI class (index 1 in both models)
            ai_prob = probs[1] if len(probs) > 1 else (1.0 - probs[0])
            return label, float(ai_prob)
        except Exception as e:
            print(f"  Classifier error: {e}")
            return "Unknown", 0.5

    def _perplexity(self, text: str) -> Optional[float]:
        """GPT-2 perplexity — lower means more predictable (AI-like)."""
        if not self._gpt2_model or not self._gpt2_tok:
            return None
        try:
            enc = self._gpt2_tok(text, return_tensors="pt").to(self._device)
            max_len = self._gpt2_model.config.n_positions
            stride = 512
            nlls = []
            seq_len = enc.input_ids.size(1)
            for i in range(0, seq_len, stride):
                begin = max(i + stride - max_len, 0)
                end = min(i + stride, seq_len)
                trg_len = end - i
                ids = enc.input_ids[:, begin:end]
                tgt = ids.clone()
                tgt[:, :-trg_len] = -100
                with torch.no_grad():
                    out = self._gpt2_model(ids, labels=tgt)
                    nlls.append(out.loss * trg_len)
            ppl = torch.exp(torch.stack(nlls).sum() / seq_len)
            return float(ppl.cpu().item())
        except Exception:
            return None

    def _vocab_entropy(self, text: str) -> float:
        words = re.findall(r"\b\w+\b", text.lower())
        if len(words) < 10:
            return 0.0
        freq: Dict[str, int] = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        total = len(words)
        ent = -sum((c / total) * np.log2(c / total) for c in freq.values())
        max_ent = np.log2(len(freq)) if len(freq) > 1 else 1.0
        return float(ent / max_ent)

    def _repetition_score(self, text: str) -> float:
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        if len(sentences) < 3:
            return 0.0
        starts = [" ".join(s.split()[:3]) for s in sentences if len(s.split()) >= 3]
        if not starts:
            return 0.0
        freq: Dict[str, int] = {}
        for s in starts:
            freq[s] = freq.get(s, 0) + 1
        return float(min(1.0, max(freq.values()) / len(starts) * 2))

    def _consistency_score(self, text: str) -> float:
        sentences = [s.strip() for s in text.split(".") if s.strip()]
        if len(sentences) < 5:
            return 0.5
        lengths = [len(s.split()) for s in sentences]
        var = float(np.var(lengths))
        return float(min(1.0, 1.0 / (1.0 + var / 10.0)))

    def _ai_pattern_indicators(self, text: str) -> List[str]:
        indicators = []
        tl = text.lower()
        ai_phrases = [
            "it's important to note", "it's worth noting",
            "in conclusion", "in summary", "furthermore",
            "moreover", "additionally", "it is worth mentioning",
            "as an ai", "as a language model",
        ]
        hits = sum(1 for p in ai_phrases if p in tl)
        if hits >= 3:
            indicators.append(f"Excessive AI-style transitions ({hits} found)")

        sentences = [s.strip() for s in text.split(".") if s.strip()]
        if len(sentences) >= 5:
            lengths = [len(s.split()) for s in sentences]
            if float(np.std(lengths)) < 3:
                indicators.append("Unnaturally uniform sentence length")

        contractions = ["don't", "can't", "won't", "isn't", "aren't"]
        if len(text.split()) > 100 and not any(c in tl for c in contractions):
            indicators.append("No contractions (formal AI style)")

        return indicators

    def _ensemble(
        self,
        p_ai: float,
        s_ai: float,
        perplexity: Optional[float],
        entropy: float,
        repetition: float,
        consistency: float,
        indicator_count: int,
    ) -> Tuple[str, float, float]:
        """
        Weighted ensemble:
          primary model   40 %
          secondary model 35 %
          statistical     25 %
        """
        # Statistical signal
        stat_score = 0.0
        if perplexity is not None:
            if perplexity < 30:
                stat_score += 0.4
            elif perplexity < 60:
                stat_score += 0.2
        if 0.6 < entropy < 0.85:
            stat_score += 0.2
        if repetition > 0.3:
            stat_score += 0.2
        if consistency > 0.7:
            stat_score += 0.1
        stat_score += min(0.3, indicator_count * 0.1)
        stat_score = min(1.0, stat_score)

        ai_prob = 0.40 * p_ai + 0.35 * s_ai + 0.25 * stat_score

        if ai_prob < 0.25:
            label, conf = "Human-written", 1.0 - ai_prob
        elif ai_prob < 0.45:
            label, conf = "Likely human-written", 1.0 - ai_prob
        elif ai_prob < 0.65:
            label, conf = "AI-assisted", ai_prob
        else:
            label, conf = "AI-generated", ai_prob

        return label, float(conf), float(ai_prob)

    @staticmethod
    def _explain(classification, p_ai, s_ai, perplexity, indicators):
        parts = [f"Text classified as '{classification}'."]
        parts.append(
            f"Primary detector: {p_ai*100:.1f}% AI probability. "
            f"Secondary detector: {s_ai*100:.1f}% AI probability."
        )
        if perplexity is not None:
            if perplexity < 50:
                parts.append(f"Low GPT-2 perplexity ({perplexity:.1f}) — highly predictable text.")
            else:
                parts.append(f"GPT-2 perplexity {perplexity:.1f} — natural variation present.")
        if indicators:
            parts.append(f"AI style indicators: {', '.join(indicators)}.")
        return " ".join(parts)

    @staticmethod
    def _empty_result():
        return {
            "engine": "ai_text_detector",
            "classification": "Unknown",
            "confidence": 0.0,
            "authenticity_score": 0.5,
            "perplexity": None,
            "vocabulary_entropy": 0.0,
            "repetition_score": 0.0,
            "consistency_score": 0.5,
            "ai_indicators": [],
            "likelihood_scores": {"human_written": 0.5, "ai_generated": 0.5},
            "explanation": "Empty input — no analysis performed.",
        }
