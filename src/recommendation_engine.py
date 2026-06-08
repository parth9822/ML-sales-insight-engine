import pandas as pd
import numpy as np

class CRMRecommendationEngine:
    """Generates next-best-action guidelines based on prediction probability and anomaly detections."""
    
    def generate_recommendation(self, deal_row: dict) -> dict:
        """Determines the prioritized action recommendation for a single opportunity."""
        prob = deal_row.get("close_probability", 0.5)
        days_since = deal_row.get("days_since_last_interaction", 0)
        age = deal_row.get("deal_age_days", 0)
        stage = deal_row.get("deal_stage", "Discovery")
        discount = deal_row.get("discount_percentage", 0.0)
        
        # Anomaly indicators (default to false if not present)
        anom_neglect = deal_row.get("anomaly_neglect", False)
        anom_stalled = deal_row.get("anomaly_stalled", False)
        anom_discount = deal_row.get("anomaly_discount", False)
        anom_value = deal_row.get("anomaly_value", False)
        
        # Recommendation decision tree
        if anom_neglect and anom_value:
            return {
                "action_type": "Executive Sponsor Outreach",
                "priority": "HIGH",
                "description": f"CRITICAL: This enterprise deal worth ${deal_row.get('deal_value', 0):,.0f} is highly neglected with only {deal_row.get('num_interactions', 0)} interactions over {age} days. Schedule an executive-level touchpoint immediately to re-engage the decision maker.",
                "confidence_score": 0.88
            }
            
        elif anom_neglect:
            return {
                "action_type": "Re-engage Account",
                "priority": "HIGH" if prob > 0.4 else "MEDIUM",
                "description": f"The account has had no contact for {days_since} days, falling below standard engagement. Send a personalized value-driven email or follow up with a technical case study.",
                "confidence_score": 0.82
            }
            
        elif anom_discount:
            return {
                "action_type": "Audit Pricing/Contract Terms",
                "priority": "HIGH",
                "description": f"The proposed discount of {discount * 100:.1f}% is significantly higher than historical won deals. Audit the pricing model and verify sales management approval status.",
                "confidence_score": 0.90
            }
            
        elif anom_stalled:
            if stage in ["Proposal", "Negotiation"]:
                return {
                    "action_type": "Accelerate Closing Review",
                    "priority": "HIGH",
                    "description": f"This deal has been lingering in the closing '{stage}' stage for {age} days. Conduct a proposal review session or offer a validation workshop to overcome final roadblocks.",
                    "confidence_score": 0.85
                }
            else:
                return {
                    "action_type": "Re-qualify Opportunity",
                    "priority": "MEDIUM",
                    "description": f"Stalled early-stage opportunity (age: {age} days). Re-verify budget availability, timeline urgency, and technical requirements before committing further engineering resources.",
                    "confidence_score": 0.79
                }
                
        elif prob >= 0.75:
            # High probability deal, standard closing push
            if days_since > 7:
                return {
                    "action_type": "Secure Final Signature",
                    "priority": "HIGH",
                    "description": f"Opportunity has a high win probability ({prob * 100:.0f}%). Send a quick inquiry to the procurement contact to check on sign-off status and prevent closing slippage.",
                    "confidence_score": 0.86
                }
            else:
                return {
                    "action_type": "Finalize Deal Checklist",
                    "priority": "MEDIUM",
                    "description": f"Healthy high-probability deal ({prob * 100:.0f}%). Ensure delivery schemas, legal addendums, and onboarding roadmaps are pre-drafted to expedite closing.",
                    "confidence_score": 0.81
                }
                
        elif prob <= 0.28:
            # Low probability deal, downshift effort
            return {
                "action_type": "Enroll in Marketing Nurture",
                "priority": "LOW",
                "description": f"Close probability is low ({prob * 100:.0f}%). Rather than high-frequency rep outreach, enroll the contact in automated marketing nurture tracks sharing relevant industry white papers.",
                "confidence_score": 0.75
            }
            
        else:
            # Standard developing deal
            return {
                "action_type": "Schedule Next Demo/Meeting",
                "priority": "MEDIUM",
                "description": "The opportunity is progressing normally. Schedule a standard product demo, custom architecture scoping, or regular status check-in to maintain pipeline momentum.",
                "confidence_score": 0.78
            }
            
    def enrich_dataframe(self, df_with_predictions: pd.DataFrame) -> pd.DataFrame:
        """Enriches a dataframe that contains predictions and anomaly flags with recommendations."""
        actions = []
        priorities = []
        descriptions = []
        confidences = []
        
        for _, row in df_with_predictions.iterrows():
            rec = self.generate_recommendation(row)
            actions.append(rec["action_type"])
            priorities.append(rec["priority"])
            descriptions.append(rec["description"])
            confidences.append(rec["confidence_score"])
            
        df_out = df_with_predictions.copy()
        df_out["next_best_action"] = actions
        df_out["action_priority"] = priorities
        df_out["action_description"] = descriptions
        df_out["recommendation_confidence"] = confidences
        
        return df_out
