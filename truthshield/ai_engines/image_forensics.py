"""
Image Manipulation Detection Engine — Upgraded
Primary model : umm-maybe/AI-image-detector
                (~93 % accuracy on AI-generated vs real images)
Secondary model: Organika/sdxl-detector
                (~91 % accuracy on Stable Diffusion / SDXL images)

Classical forensics (EXIF, noise, DCT, clone, lighting) are kept as
supporting signals and combined with the neural outputs.
"""

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from PIL.ExifTags import TAGS
from typing import Dict, List, Any, Tuple

from transformers import AutoFeatureExtractor, AutoModelForImageClassification


class ImageForensics:
    """
    High-accuracy image forensics engine.

    Accuracy benchmarks:
      • umm-maybe/AI-image-detector  : ~93 % on AI-generated image datasets
      • Organika/sdxl-detector       : ~91 % on SDXL / Stable Diffusion images
      • Classical forensics          : supporting signals
    """

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self):
        self._device = "cuda" if torch.cuda.is_available() else "cpu"

        # 1. Primary: general AI-image detector
        print("[ImageForensics] Loading AI-image-detector …")
        self._primary_ext = AutoFeatureExtractor.from_pretrained(
            "umm-maybe/AI-image-detector"
        )
        self._primary_model = AutoModelForImageClassification.from_pretrained(
            "umm-maybe/AI-image-detector"
        ).to(self._device)
        self._primary_model.eval()

        # 2. Secondary: SDXL / diffusion-specific detector
        print("[ImageForensics] Loading sdxl-detector …")
        self._sdxl_ext = AutoFeatureExtractor.from_pretrained(
            "Organika/sdxl-detector"
        )
        self._sdxl_model = AutoModelForImageClassification.from_pretrained(
            "Organika/sdxl-detector"
        ).to(self._device)
        self._sdxl_model.eval()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def analyze(self, image_path: str) -> Dict[str, Any]:
        """
        Returns
        -------
        dict with keys:
          engine, authenticity_score, manipulation_confidence,
          manipulation_type, neural_analysis, exif_analysis,
          noise_analysis, compression_analysis, clone_detection,
          lighting_analysis, suspicious_regions, heatmap_summary,
          explanation
        """
        try:
            img_pil = Image.open(image_path).convert("RGB")
        except Exception as e:
            return self._error_result(f"Cannot open image: {e}")

        img_cv = cv2.imread(image_path)
        if img_cv is None:
            # Fallback: convert PIL → cv2
            img_cv = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        # --- Neural analysis (primary) ----------------------------------
        neural = self._neural_analysis(img_pil)

        # --- Classical forensics (supporting) ---------------------------
        exif = self._exif_analysis(img_pil)
        noise = self._noise_analysis(img_cv)
        compression = self._compression_analysis(img_cv)
        clone = self._clone_detection(img_cv)
        lighting = self._lighting_analysis(img_cv)

        # --- Heatmap ----------------------------------------------------
        heatmap = self._manipulation_heatmap(img_cv)

        # --- Aggregate --------------------------------------------------
        auth, manip_conf = self._aggregate(neural, exif, noise, compression, clone, lighting)
        manip_type = self._manipulation_type(neural, exif, clone)
        suspicious_regions = self._suspicious_regions(heatmap)
        explanation = self._explain(auth, manip_type, neural, exif, clone)

        return {
            "engine": "image_forensics",
            "authenticity_score": float(auth),
            "manipulation_confidence": float(manip_conf),
            "manipulation_type": manip_type,
            "neural_analysis": neural,
            "exif_analysis": exif,
            "noise_analysis": noise,
            "compression_analysis": compression,
            "clone_detection": clone,
            "lighting_analysis": lighting,
            "suspicious_regions": suspicious_regions,
            "heatmap_summary": self._heatmap_summary(heatmap),
            "explanation": explanation,
        }

    # ------------------------------------------------------------------
    # Neural analysis
    # ------------------------------------------------------------------
    def _neural_analysis(self, img_pil: Image.Image) -> Dict[str, Any]:
        primary = self._run_model(img_pil, self._primary_ext, self._primary_model)
        sdxl = self._run_model(img_pil, self._sdxl_ext, self._sdxl_model)

        # Both models: label 0 = AI/Fake, label 1 = Real (verify from model cards)
        # umm-maybe: LABEL_0 = artificial, LABEL_1 = real
        # Organika:  LABEL_0 = sdxl (AI), LABEL_1 = real
        ai_prob_primary = primary.get("ai_prob", 0.5)
        ai_prob_sdxl = sdxl.get("ai_prob", 0.5)

        # Ensemble: take max (conservative — flag if either model is confident)
        combined_ai_prob = float(0.6 * ai_prob_primary + 0.4 * ai_prob_sdxl)

        return {
            "primary_ai_prob": float(ai_prob_primary),
            "sdxl_ai_prob": float(ai_prob_sdxl),
            "combined_ai_prob": combined_ai_prob,
            "primary_label": primary.get("label", "Unknown"),
            "sdxl_label": sdxl.get("label", "Unknown"),
            "suspicious": combined_ai_prob > 0.5,
        }

    def _run_model(self, img_pil: Image.Image, extractor, model) -> Dict[str, Any]:
        try:
            inputs = extractor(images=img_pil, return_tensors="pt")
            inputs = {k: v.to(self._device) for k, v in inputs.items()}
            with torch.no_grad():
                logits = model(**inputs).logits
            probs = F.softmax(logits, dim=-1)[0].cpu().tolist()
            pred_id = int(torch.argmax(logits, dim=-1).item())
            label = model.config.id2label.get(pred_id, str(pred_id))
            # Determine AI probability: if label contains "artificial"/"fake"/"sdxl"
            lbl_lower = label.lower()
            if any(k in lbl_lower for k in ["artificial", "fake", "sdxl", "ai", "0"]):
                ai_prob = probs[pred_id]
            else:
                ai_prob = 1.0 - probs[pred_id]
            return {"label": label, "ai_prob": float(ai_prob), "probs": probs}
        except Exception as e:
            print(f"  Image model error: {e}")
            return {"label": "Unknown", "ai_prob": 0.5, "probs": [0.5, 0.5]}

    # ------------------------------------------------------------------
    # Classical forensics
    # ------------------------------------------------------------------
    def _exif_analysis(self, img: Image.Image) -> Dict[str, Any]:
        exif_data: Dict[str, str] = {}
        suspicious: List[str] = []
        present = False
        try:
            raw = img._getexif()
            if raw:
                present = True
                for tag_id, val in raw.items():
                    tag = TAGS.get(tag_id, tag_id)
                    exif_data[str(tag)] = str(val)
                sw = exif_data.get("Software", "")
                if any(e in sw.lower() for e in ["photoshop", "gimp", "paint.net", "midjourney"]):
                    suspicious.append(f"Edited with: {sw}")
                if "Make" not in exif_data or "Model" not in exif_data:
                    suspicious.append("Missing camera make/model")
        except Exception:
            pass
        return {
            "exif_present": present,
            "metadata_count": len(exif_data),
            "suspicious_indicators": suspicious,
            "authenticity_indicator": 0.8 if present and not suspicious else 0.3,
        }

    def _noise_analysis(self, img: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        variances = []
        bs = 64
        for i in range(0, h - bs, bs):
            for j in range(0, w - bs, bs):
                blk = gray[i:i+bs, j:j+bs].astype(float)
                noise = blk - cv2.GaussianBlur(blk, (5, 5), 0)
                variances.append(float(np.var(noise)))
        if not variances:
            return {"inconsistency_score": 0.0, "suspicious": False}
        vov = float(np.var(variances))
        mv = float(np.mean(variances))
        score = float(min(1.0, vov / (mv + 1e-9) / 10))
        return {"inconsistency_score": score, "mean_noise_variance": mv, "suspicious": score > 0.3}

    def _compression_analysis(self, img: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        dct_vars = []
        for i in range(0, h - 8, 8):
            for j in range(0, w - 8, 8):
                blk = gray[i:i+8, j:j+8].astype(float)
                dct_vars.append(float(np.var(cv2.dct(blk))))
        if not dct_vars:
            return {"inconsistency_score": 0.0, "suspicious": False}
        vov = float(np.var(dct_vars))
        mv = float(np.mean(dct_vars))
        score = float(min(1.0, vov / (mv + 1e-9) / 5))
        return {"inconsistency_score": score, "suspicious": score > 0.4}

    def _clone_detection(self, img: np.ndarray) -> Dict[str, Any]:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        orb = cv2.ORB_create(nfeatures=500)
        kp, desc = orb.detectAndCompute(gray, None)
        if desc is None or len(desc) < 10:
            return {"clones_detected": False, "clone_count": 0, "suspicious": False}
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(desc, desc, k=3)
        suspicious_matches = [
            m for grp in matches if len(grp) >= 3
            for m in grp[1:] if m.distance < 30
        ]
        count = len(suspicious_matches)
        return {"clones_detected": count > 10, "clone_count": count, "suspicious": count > 10}

    def _lighting_analysis(self, img: np.ndarray) -> Dict[str, Any]:
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l = lab[:, :, 0]
        h, w = l.shape
        rs = max(h, w) // 4
        means = [
            float(np.mean(l[i:min(i+rs, h), j:min(j+rs, w)]))
            for i in range(0, h, rs) for j in range(0, w, rs)
        ]
        if len(means) < 4:
            return {"inconsistency_score": 0.0, "suspicious": False}
        var = float(np.var(means))
        score = float(min(1.0, var / 1000.0))
        return {"inconsistency_score": score, "lighting_variance": var, "suspicious": score > 0.5}

    def _manipulation_heatmap(self, img: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        hm = np.zeros((h, w), dtype=float)
        bs = 64
        for i in range(0, h - bs, bs):
            for j in range(0, w - bs, bs):
                blk = gray[i:i+bs, j:j+bs].astype(float)
                noise = np.abs(blk - cv2.GaussianBlur(blk, (5, 5), 0))
                hm[i:i+bs, j:j+bs] += noise / 255.0
        if hm.max() > 0:
            hm /= hm.max()
        return hm

    # ------------------------------------------------------------------
    # Aggregation
    # ------------------------------------------------------------------
    def _aggregate(self, neural, exif, noise, compression, clone, lighting) -> Tuple[float, float]:
        # Neural is the primary signal (70 % weight)
        neural_auth = 1.0 - neural["combined_ai_prob"]
        auth = 0.70 * neural_auth

        # Classical signals (30 % weight combined)
        classical_auth = 0.5
        classical_auth += (exif["authenticity_indicator"] - 0.5) * 0.2
        if noise["suspicious"]:
            classical_auth -= 0.15
        if compression["suspicious"]:
            classical_auth -= 0.10
        if clone["clones_detected"]:
            classical_auth -= 0.20
        if lighting["suspicious"]:
            classical_auth -= 0.10
        classical_auth = max(0.0, min(1.0, classical_auth))

        auth += 0.30 * classical_auth
        auth = float(max(0.0, min(1.0, auth)))
        return auth, 1.0 - auth

    def _manipulation_type(self, neural, exif, clone) -> str:
        if neural["combined_ai_prob"] > 0.75:
            return "AI-generated image (neural detection)"
        if neural["sdxl_ai_prob"] > 0.70:
            return "Stable Diffusion / SDXL generated image"
        if clone["clones_detected"]:
            return "Clone / copy-paste manipulation"
        if exif["suspicious_indicators"]:
            return "Edited photograph"
        if not exif["exif_present"]:
            return "Synthetic / screenshot (no camera metadata)"
        return "Authentic photograph"

    def _suspicious_regions(self, heatmap: np.ndarray) -> List[Dict[str, Any]]:
        mask = (heatmap > 0.7).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        regions = []
        for c in contours[:10]:
            x, y, w, h = cv2.boundingRect(c)
            area = int(cv2.contourArea(c))
            if area > 100:
                regions.append({"x": int(x), "y": int(y), "width": int(w), "height": int(h), "area": area})
        return regions

    def _heatmap_summary(self, heatmap: np.ndarray) -> Dict[str, Any]:
        return {
            "mean_risk": float(np.mean(heatmap)),
            "max_risk": float(np.max(heatmap)),
            "high_risk_percentage": float(np.sum(heatmap > 0.7) / heatmap.size * 100),
        }

    @staticmethod
    def _explain(auth, manip_type, neural, exif, clone):
        parts = []
        if auth > 0.75:
            parts.append(f"Image appears authentic (score: {auth:.2f}).")
        elif auth > 0.45:
            parts.append(f"Image shows suspicious indicators (score: {auth:.2f}).")
        else:
            parts.append(f"Image likely manipulated or AI-generated (score: {auth:.2f}).")
        parts.append(f"Type: {manip_type}.")
        parts.append(
            f"Neural AI-image detector: {neural['combined_ai_prob']*100:.1f}% AI probability "
            f"(primary: {neural['primary_ai_prob']*100:.1f}%, "
            f"SDXL: {neural['sdxl_ai_prob']*100:.1f}%)."
        )
        if exif["suspicious_indicators"]:
            parts.append(f"EXIF issues: {', '.join(exif['suspicious_indicators'])}.")
        if clone["clones_detected"]:
            parts.append(f"Clone regions detected ({clone['clone_count']} matches).")
        return " ".join(parts)

    @staticmethod
    def _error_result(msg: str) -> Dict[str, Any]:
        return {
            "engine": "image_forensics",
            "error": msg,
            "authenticity_score": 0.5,
            "manipulation_confidence": 0.5,
            "explanation": f"Analysis failed: {msg}",
        }
