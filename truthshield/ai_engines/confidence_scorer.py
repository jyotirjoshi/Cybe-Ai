"""
AI Confidence Scoring Engine
Aggregates outputs from multiple AI systems into centralized authenticity scores
and risk classifications.
"""
from typing import Dict, List, Any
import numpy as np


class ConfidenceScorer:
    """
    Confidence scoring engine that evaluates:
    - Authenticity probability
    - Manipulation probability
    - AI-generation likelihood
    - Threat severity
    - Risk classification
    - Model certainty
    """
    
    def __init__(self):
        # Configurable thresholds for risk classification
        self.thresholds = {
            "safe": 0.8,           # authenticity >= 0.8
            "low_risk": 0.6,       # authenticity >= 0.6
            "medium_risk": 0.4,    # authenticity >= 0.4
            "high_risk": 0.2,      # authenticity >= 0.2
            "critical": 0.0        # authenticity < 0.2
        }
        
        # Engine weights (can be configured per deployment)
        self.engine_weights = {
            "fake_news_detector": 1.0,
            "ai_text_detector": 0.9,
            "deepfake_detector": 1.0,
            "image_forensics": 1.0,
            "audio_forensics": 1.0,
            "text": 0.8,  # Legacy simple text analysis
            "image": 0.7,  # Legacy simple image analysis
            "video": 0.9,  # Legacy simple video analysis
            "audio": 0.8   # Legacy simple audio analysis
        }
    
    def aggregate_results(
        self,
        engine_results: List[Dict[str, Any]],
        media_type: str
    ) -> Dict[str, Any]:
        """
        Aggregate results from multiple AI engines into unified score.
        
        Args:
            engine_results: List of results from different AI engines
            media_type: Type of media analyzed
            
        Returns:
            Dict containing:
            - aggregated_authenticity_score: Overall authenticity (0-1)
            - aggregated_manipulation_confidence: Overall manipulation confidence (0-1)
            - risk_level: Safe/Low/Medium/High/Critical
            - threat_classification: Threat category
            - model_certainty: Confidence in the assessment
            - engine_consensus: Agreement level between engines
            - individual_scores: Breakdown by engine
            - explanation: Reasoning summary
        """
        
        if not engine_results:
            return self._default_result()
        
        # Extract authenticity scores from each engine
        authenticity_scores = []
        manipulation_scores = []
        engine_names = []
        
        for result in engine_results:
            engine_name = result.get("engine", "unknown")
            engine_names.append(engine_name)
            
            # Extract authenticity score (different engines use different keys)
            auth_score = self._extract_authenticity_score(result)
            manip_score = self._extract_manipulation_score(result)
            
            # Apply engine weight
            weight = self.engine_weights.get(engine_name, 0.5)
            
            authenticity_scores.append({
                "engine": engine_name,
                "score": auth_score,
                "weight": weight
            })
            
            manipulation_scores.append({
                "engine": engine_name,
                "score": manip_score,
                "weight": weight
            })
        
        # Calculate weighted average
        total_weight = sum(s["weight"] for s in authenticity_scores)
        
        aggregated_authenticity = sum(
            s["score"] * s["weight"] for s in authenticity_scores
        ) / total_weight if total_weight > 0 else 0.5
        
        aggregated_manipulation = sum(
            s["score"] * s["weight"] for s in manipulation_scores
        ) / total_weight if total_weight > 0 else 0.5
        
        # Calculate engine consensus (how much engines agree)
        consensus = self._calculate_consensus(authenticity_scores)
        
        # Calculate model certainty
        certainty = self._calculate_certainty(
            aggregated_authenticity, consensus, len(engine_results)
        )
        
        # Classify risk level
        risk_level = self._classify_risk(aggregated_authenticity)
        
        # Classify threat
        threat_classification = self._classify_threat(
            aggregated_authenticity, aggregated_manipulation, media_type, engine_results
        )
        
        # Generate explanation
        explanation = self._generate_explanation(
            aggregated_authenticity, risk_level, threat_classification,
            consensus, engine_results
        )
        
        return {
            "aggregated_authenticity_score": float(aggregated_authenticity),
            "aggregated_manipulation_confidence": float(aggregated_manipulation),
            "risk_level": risk_level,
            "threat_classification": threat_classification,
            "model_certainty": float(certainty),
            "engine_consensus": float(consensus),
            "engines_analyzed": len(engine_results),
            "individual_scores": [
                {
                    "engine": s["engine"],
                    "authenticity_score": s["score"],
                    "weight": s["weight"]
                }
                for s in authenticity_scores
            ],
            "explanation": explanation
        }
    
    def _extract_authenticity_score(self, result: Dict[str, Any]) -> float:
        """Extract authenticity score from engine result."""
        # Try different possible keys
        if "authenticity_score" in result:
            return float(result["authenticity_score"])
        elif "confidence" in result:
            # Some engines use confidence for authenticity
            classification = result.get("classification", "").lower()
            if "authentic" in classification or "human" in classification:
                return float(result["confidence"])
            else:
                return 1.0 - float(result["confidence"])
        elif "likelihood_scores" in result:
            return float(result["likelihood_scores"].get("human_written", 0.5))
        else:
            # Fallback to 0.5 (unknown)
            return 0.5
    
    def _extract_manipulation_score(self, result: Dict[str, Any]) -> float:
        """Extract manipulation confidence from engine result."""
        if "manipulation_confidence" in result:
            return float(result["manipulation_confidence"])
        elif "deepfake_confidence" in result:
            return float(result["deepfake_confidence"])
        elif "cloning_confidence" in result:
            return float(result["cloning_confidence"])
        elif "confidence" in result:
            classification = result.get("classification", "").lower()
            if any(word in classification for word in ["fake", "manipulated", "ai-generated", "synthetic"]):
                return float(result["confidence"])
            else:
                return 1.0 - float(result["confidence"])
        else:
            return 1.0 - self._extract_authenticity_score(result)
    
    def _calculate_consensus(self, scores: List[Dict[str, float]]) -> float:
        """
        Calculate consensus between engines.
        Returns 0-1, where 1 = perfect agreement.
        """
        if len(scores) < 2:
            return 1.0
        
        score_values = [s["score"] for s in scores]
        variance = np.var(score_values)
        
        # Convert variance to consensus (lower variance = higher consensus)
        consensus = 1.0 / (1.0 + variance * 10)
        
        return float(consensus)
    
    def _calculate_certainty(
        self,
        authenticity: float,
        consensus: float,
        num_engines: int
    ) -> float:
        """
        Calculate model certainty based on multiple factors.
        """
        # Certainty increases with:
        # 1. More engines analyzed
        # 2. Higher consensus
        # 3. Scores far from 0.5 (decisive results)
        
        engine_factor = min(1.0, num_engines / 5.0)  # Max at 5 engines
        consensus_factor = consensus
        decisiveness = abs(authenticity - 0.5) * 2  # 0 at 0.5, 1 at 0 or 1
        
        certainty = (engine_factor * 0.3 + consensus_factor * 0.4 + decisiveness * 0.3)
        
        return float(certainty)
    
    def _classify_risk(self, authenticity: float) -> str:
        """Classify risk level based on authenticity score."""
        if authenticity >= self.thresholds["safe"]:
            return "Safe"
        elif authenticity >= self.thresholds["low_risk"]:
            return "Low Risk"
        elif authenticity >= self.thresholds["medium_risk"]:
            return "Medium Risk"
        elif authenticity >= self.thresholds["high_risk"]:
            return "High Risk"
        else:
            return "Critical Threat"
    
    def _classify_threat(
        self,
        authenticity: float,
        manipulation: float,
        media_type: str,
        engine_results: List[Dict[str, Any]]
    ) -> str:
        """Classify threat type based on analysis results."""
        
        # Check for specific threat indicators from engines
        threat_indicators = []
        
        for result in engine_results:
            classification = result.get("classification", "")
            manipulation_type = result.get("manipulation_type", "")
            
            if "propaganda" in classification.lower():
                threat_indicators.append("Propaganda")
            elif "fake" in classification.lower():
                threat_indicators.append("Misinformation")
            elif "deepfake" in manipulation_type.lower():
                threat_indicators.append("Deepfake")
            elif "cloning" in manipulation_type.lower():
                threat_indicators.append("Voice Cloning")
            elif "ai-generated" in classification.lower():
                threat_indicators.append("AI-Generated Content")
            elif "manipulated" in classification.lower():
                threat_indicators.append("Media Manipulation")
        
        if threat_indicators:
            return " / ".join(set(threat_indicators))
        
        # Fallback classification
        if manipulation > 0.7:
            return f"High Confidence {media_type.title()} Manipulation"
        elif manipulation > 0.5:
            return f"Suspected {media_type.title()} Manipulation"
        elif authenticity > 0.7:
            return "Authentic Content"
        else:
            return "Inconclusive"
    
    def _generate_explanation(
        self,
        authenticity: float,
        risk_level: str,
        threat_classification: str,
        consensus: float,
        engine_results: List[Dict[str, Any]]
    ) -> str:
        """Generate human-readable explanation of the assessment."""
        parts = []
        
        # Overall assessment
        parts.append(
            f"Content assessed as '{risk_level}' with {authenticity*100:.1f}% authenticity confidence."
        )
        
        # Threat classification
        if threat_classification != "Authentic Content":
            parts.append(f"Threat classification: {threat_classification}.")
        
        # Consensus
        if consensus > 0.8:
            parts.append(f"High consensus ({consensus*100:.0f}%) between AI engines.")
        elif consensus < 0.5:
            parts.append(f"Low consensus ({consensus*100:.0f}%) - conflicting indicators detected.")
        
        # Engine-specific findings
        key_findings = []
        for result in engine_results:
            engine = result.get("engine", "")
            explanation = result.get("explanation", "")
            
            if explanation and len(explanation) > 20:
                # Extract first sentence
                first_sentence = explanation.split('.')[0] + '.'
                key_findings.append(f"{engine}: {first_sentence}")
        
        if key_findings:
            parts.append("Key findings: " + " ".join(key_findings[:3]))  # Top 3
        
        return " ".join(parts)
    
    def _default_result(self) -> Dict[str, Any]:
        """Return default result when no engines analyzed."""
        return {
            "aggregated_authenticity_score": 0.5,
            "aggregated_manipulation_confidence": 0.5,
            "risk_level": "Unknown",
            "threat_classification": "No Analysis",
            "model_certainty": 0.0,
            "engine_consensus": 0.0,
            "engines_analyzed": 0,
            "individual_scores": [],
            "explanation": "No AI engines were able to analyze this content."
        }
    
    def configure_thresholds(self, thresholds: Dict[str, float]):
        """Configure custom risk thresholds for enterprise deployments."""
        self.thresholds.update(thresholds)
    
    def configure_weights(self, weights: Dict[str, float]):
        """Configure custom engine weights for specific use cases."""
        self.engine_weights.update(weights)
