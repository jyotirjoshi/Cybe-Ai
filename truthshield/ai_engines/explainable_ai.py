"""
Explainable AI Framework
Generates human-readable explanations, visualizations, and reasoning summaries
for all AI-generated results.
"""
from typing import Dict, List, Any
import numpy as np


class ExplainableAI:
    """
    Explainable AI framework that generates:
    - AI heatmaps
    - Confidence graphs
    - Reasoning summaries
    - Manipulation overlays
    - Suspicious timestamps
    - Threat indicators
    """
    
    def __init__(self):
        pass
    
    def generate_explanation(
        self,
        engine_results: List[Dict[str, Any]],
        aggregated_result: Dict[str, Any],
        media_type: str
    ) -> Dict[str, Any]:
        """
        Generate comprehensive explainable AI output.
        
        Returns:
            Dict containing:
            - summary: High-level explanation
            - detailed_reasoning: Step-by-step analysis
            - visual_indicators: Heatmaps, timestamps, regions
            - confidence_breakdown: Per-engine confidence
            - threat_indicators: Specific red flags
            - recommendations: Suggested actions
        """
        
        # Generate summary
        summary = self._generate_summary(aggregated_result, media_type)
        
        # Generate detailed reasoning
        detailed_reasoning = self._generate_detailed_reasoning(
            engine_results, aggregated_result
        )
        
        # Extract visual indicators
        visual_indicators = self._extract_visual_indicators(
            engine_results, media_type
        )
        
        # Generate confidence breakdown
        confidence_breakdown = self._generate_confidence_breakdown(
            engine_results, aggregated_result
        )
        
        # Extract threat indicators
        threat_indicators = self._extract_threat_indicators(engine_results)
        
        # Generate recommendations
        recommendations = self._generate_recommendations(
            aggregated_result, threat_indicators
        )
        
        return {
            "summary": summary,
            "detailed_reasoning": detailed_reasoning,
            "visual_indicators": visual_indicators,
            "confidence_breakdown": confidence_breakdown,
            "threat_indicators": threat_indicators,
            "recommendations": recommendations
        }
    
    def _generate_summary(
        self,
        aggregated_result: Dict[str, Any],
        media_type: str
    ) -> str:
        """Generate high-level summary explanation."""
        
        risk_level = aggregated_result.get("risk_level", "Unknown")
        authenticity = aggregated_result.get("aggregated_authenticity_score", 0.5)
        threat = aggregated_result.get("threat_classification", "Unknown")
        certainty = aggregated_result.get("model_certainty", 0.5)
        
        summary_parts = []
        
        # Risk assessment
        if risk_level == "Safe":
            summary_parts.append(
                f"This {media_type} content appears authentic with high confidence ({authenticity*100:.0f}%)."
            )
        elif risk_level in ["Low Risk", "Medium Risk"]:
            summary_parts.append(
                f"This {media_type} content shows some suspicious indicators ({risk_level}, {authenticity*100:.0f}% authenticity)."
            )
        else:
            summary_parts.append(
                f"This {media_type} content is likely manipulated or fake ({risk_level}, {authenticity*100:.0f}% authenticity)."
            )
        
        # Threat classification
        if threat != "Authentic Content" and threat != "Inconclusive":
            summary_parts.append(f"Detected threat: {threat}.")
        
        # Certainty
        if certainty > 0.8:
            summary_parts.append("AI models show high confidence in this assessment.")
        elif certainty < 0.5:
            summary_parts.append("AI models show low confidence - manual review recommended.")
        
        return " ".join(summary_parts)
    
    def _generate_detailed_reasoning(
        self,
        engine_results: List[Dict[str, Any]],
        aggregated_result: Dict[str, Any]
    ) -> List[Dict[str, str]]:
        """Generate step-by-step reasoning for each engine."""
        
        reasoning_steps = []
        
        for result in engine_results:
            engine_name = result.get("engine", "Unknown Engine")
            explanation = result.get("explanation", "No explanation available")
            
            # Extract key metrics
            metrics = {}
            if "authenticity_score" in result:
                metrics["Authenticity"] = f"{result['authenticity_score']*100:.1f}%"
            if "confidence" in result:
                metrics["Confidence"] = f"{result['confidence']*100:.1f}%"
            if "classification" in result:
                metrics["Classification"] = result["classification"]
            
            reasoning_steps.append({
                "engine": engine_name,
                "explanation": explanation,
                "metrics": metrics
            })
        
        # Add aggregation step
        reasoning_steps.append({
            "engine": "Aggregation Engine",
            "explanation": aggregated_result.get("explanation", ""),
            "metrics": {
                "Final Authenticity": f"{aggregated_result.get('aggregated_authenticity_score', 0)*100:.1f}%",
                "Risk Level": aggregated_result.get("risk_level", "Unknown"),
                "Certainty": f"{aggregated_result.get('model_certainty', 0)*100:.1f}%"
            }
        })
        
        return reasoning_steps
    
    def _extract_visual_indicators(
        self,
        engine_results: List[Dict[str, Any]],
        media_type: str
    ) -> Dict[str, Any]:
        """Extract visual indicators (heatmaps, timestamps, regions)."""
        
        indicators = {
            "heatmaps": [],
            "suspicious_regions": [],
            "suspicious_timestamps": [],
            "suspicious_frames": []
        }
        
        for result in engine_results:
            engine = result.get("engine", "")
            
            # Image/Video heatmaps
            if "heatmap_summary" in result:
                indicators["heatmaps"].append({
                    "engine": engine,
                    "summary": result["heatmap_summary"]
                })
            
            if "frame_heatmap" in result:
                indicators["heatmaps"].append({
                    "engine": engine,
                    "type": "frame_heatmap",
                    "data": result["frame_heatmap"][:10]  # First 10 frames
                })
            
            if "sentence_heatmap" in result:
                indicators["heatmaps"].append({
                    "engine": engine,
                    "type": "sentence_heatmap",
                    "data": result["sentence_heatmap"][:10]  # First 10 sentences
                })
            
            # Suspicious regions (images)
            if "suspicious_regions" in result:
                indicators["suspicious_regions"].extend([
                    {
                        "engine": engine,
                        **region
                    }
                    for region in result["suspicious_regions"][:5]
                ])
            
            # Suspicious timestamps (audio/video)
            if "suspicious_segments" in result:
                indicators["suspicious_timestamps"].extend([
                    {
                        "engine": engine,
                        **segment
                    }
                    for segment in result["suspicious_segments"][:5]
                ])
            
            # Suspicious frames (video)
            if "suspicious_frames" in result:
                indicators["suspicious_frames"].extend([
                    {
                        "engine": engine,
                        "frame_index": frame
                    }
                    for frame in result["suspicious_frames"][:10]
                ])
        
        return indicators
    
    def _generate_confidence_breakdown(
        self,
        engine_results: List[Dict[str, Any]],
        aggregated_result: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Generate confidence breakdown visualization data."""
        
        individual_scores = aggregated_result.get("individual_scores", [])
        
        breakdown = {
            "per_engine": individual_scores,
            "consensus": aggregated_result.get("engine_consensus", 0.0),
            "certainty": aggregated_result.get("model_certainty", 0.0),
            "aggregated": aggregated_result.get("aggregated_authenticity_score", 0.5)
        }
        
        # Calculate score distribution
        if individual_scores:
            scores = [s["authenticity_score"] for s in individual_scores]
            breakdown["distribution"] = {
                "mean": float(np.mean(scores)),
                "std": float(np.std(scores)),
                "min": float(np.min(scores)),
                "max": float(np.max(scores))
            }
        
        return breakdown
    
    def _extract_threat_indicators(
        self,
        engine_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Extract specific threat indicators from engine results."""
        
        indicators = []
        
        for result in engine_results:
            engine = result.get("engine", "")
            
            # Linguistic anomalies (text)
            if "linguistic_anomalies" in result and result["linguistic_anomalies"]:
                for anomaly in result["linguistic_anomalies"]:
                    indicators.append({
                        "type": "Linguistic Anomaly",
                        "engine": engine,
                        "description": anomaly,
                        "severity": "Medium"
                    })
            
            # AI indicators (text)
            if "ai_indicators" in result and result["ai_indicators"]:
                for indicator in result["ai_indicators"]:
                    indicators.append({
                        "type": "AI Generation Indicator",
                        "engine": engine,
                        "description": indicator,
                        "severity": "High"
                    })
            
            # Temporal anomalies (video)
            if "temporal_anomalies" in result and result["temporal_anomalies"]:
                for anomaly in result["temporal_anomalies"]:
                    indicators.append({
                        "type": "Temporal Anomaly",
                        "engine": engine,
                        "description": anomaly,
                        "severity": "High"
                    })
            
            # Blink anomalies (video)
            if "blink_anomalies" in result and result["blink_anomalies"]:
                for anomaly in result["blink_anomalies"]:
                    indicators.append({
                        "type": "Blink Pattern Anomaly",
                        "engine": engine,
                        "description": anomaly,
                        "severity": "Medium"
                    })
            
            # EXIF issues (image)
            if "exif_analysis" in result:
                exif = result["exif_analysis"]
                if exif.get("suspicious_indicators"):
                    for indicator in exif["suspicious_indicators"]:
                        indicators.append({
                            "type": "EXIF Metadata Issue",
                            "engine": engine,
                            "description": indicator,
                            "severity": "Medium"
                        })
            
            # Clone detection (image)
            if result.get("clone_detection", {}).get("clones_detected"):
                indicators.append({
                    "type": "Clone Region Detected",
                    "engine": engine,
                    "description": f"Found {result['clone_detection']['clone_count']} cloned regions",
                    "severity": "High"
                })
            
            # GAN detection (image)
            if result.get("gan_analysis", {}).get("suspicious"):
                indicators.append({
                    "type": "GAN Fingerprint",
                    "engine": engine,
                    "description": "AI-generated image indicators detected",
                    "severity": "Critical"
                })
            
            # Splicing detection (audio)
            if result.get("splice_analysis", {}).get("suspicious"):
                indicators.append({
                    "type": "Audio Splicing",
                    "engine": engine,
                    "description": f"Detected {result['splice_analysis']['splice_candidates']} splice points",
                    "severity": "High"
                })
        
        return indicators
    
    def _generate_recommendations(
        self,
        aggregated_result: Dict[str, Any],
        threat_indicators: List[Dict[str, Any]]
    ) -> List[str]:
        """Generate actionable recommendations based on analysis."""
        
        recommendations = []
        
        risk_level = aggregated_result.get("risk_level", "Unknown")
        certainty = aggregated_result.get("model_certainty", 0.5)
        threat = aggregated_result.get("threat_classification", "")
        
        # Risk-based recommendations
        if risk_level == "Critical Threat":
            recommendations.append("⚠️ CRITICAL: Do not trust or share this content")
            recommendations.append("Flag for immediate investigation by security team")
            recommendations.append("Consider reporting to relevant authorities")
        elif risk_level == "High Risk":
            recommendations.append("⚠️ HIGH RISK: Treat this content with extreme caution")
            recommendations.append("Verify through independent sources before use")
            recommendations.append("Flag for manual expert review")
        elif risk_level == "Medium Risk":
            recommendations.append("⚠️ MEDIUM RISK: Additional verification recommended")
            recommendations.append("Cross-reference with other sources")
        elif risk_level == "Low Risk":
            recommendations.append("✓ LOW RISK: Content appears mostly authentic")
            recommendations.append("Standard verification procedures apply")
        else:
            recommendations.append("✓ SAFE: Content appears authentic")
        
        # Certainty-based recommendations
        if certainty < 0.5:
            recommendations.append("⚠️ Low AI confidence - manual expert review strongly recommended")
        
        # Threat-specific recommendations
        if "Deepfake" in threat:
            recommendations.append("Deepfake detected - verify speaker identity through alternative channels")
        elif "Voice Cloning" in threat:
            recommendations.append("Voice cloning suspected - confirm identity through secure callback")
        elif "Propaganda" in threat:
            recommendations.append("Propaganda indicators detected - analyze source credibility")
        elif "AI-Generated" in threat:
            recommendations.append("AI-generated content - verify claims independently")
        
        # Indicator-based recommendations
        critical_indicators = [i for i in threat_indicators if i.get("severity") == "Critical"]
        if critical_indicators:
            recommendations.append(f"Found {len(critical_indicators)} critical threat indicators")
        
        return recommendations
