import os
import logging
from typing import Optional, List
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib

# Import custom pipelines
from features import CRMSalesFeaturePipeline
from anomaly_detection import CRMAnomalyDetector
from recommendation_engine import CRMRecommendationEngine

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

app = FastAPI(
    title="ML Sales Insight Engine API",
    description="Inference and decision support API for Sales Opportunity Detection and Forecasting",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and pipeline variables
feature_pipeline: Optional[CRMSalesFeaturePipeline] = None
opportunity_classifier = None
revenue_regressor = None
anomaly_detector: Optional[CRMAnomalyDetector] = None
recommendation_engine = CRMRecommendationEngine()

MODELS_DIR = "models"
DATA_DIR = "data"

@app.on_event("startup")
def load_artifacts():
    """Load all serialized machine learning models and pipelines on application startup."""
    global feature_pipeline, opportunity_classifier, revenue_regressor, anomaly_detector
    
    pipeline_path = os.path.join(MODELS_DIR, "feature_pipeline.joblib")
    classifier_path = os.path.join(MODELS_DIR, "opportunity_classifier.joblib")
    regressor_path = os.path.join(MODELS_DIR, "revenue_regressor.joblib")
    detector_path = os.path.join(MODELS_DIR, "anomaly_detector.joblib")
    
    # Check if files exist, if not, log warning
    if not all(os.path.exists(p) for p in [pipeline_path, classifier_path, regressor_path, detector_path]):
        logger.warning("Model artifacts are missing! Please run 'python src/train.py' first.")
        return
        
    try:
        feature_pipeline = CRMSalesFeaturePipeline.load(pipeline_path)
        opportunity_classifier = joblib.load(classifier_path)
        revenue_regressor = joblib.load(regressor_path)
        anomaly_detector = CRMAnomalyDetector.load(detector_path)
        logger.info("All ML model artifacts loaded successfully.")
    except Exception as e:
        logger.error(f"Error loading model artifacts: {str(e)}")

# Pydantic input models
class OpportunityInput(BaseModel):
    opportunity_id: str = Field(default="OP-9999", description="Opportunity Unique ID")
    opportunity_name: str = Field(default="SaaS Suite Scoping", description="Deal Name")
    industry: str = Field(default="Technology", description="Industry Sector")
    lead_source: str = Field(default="Inbound Web", description="Source of Lead")
    account_tier: str = Field(default="Mid-Market", description="Account Tier classification")
    sales_rep: str = Field(default="Emma Vance", description="Assigned Sales Representative")
    deal_value: float = Field(default=85000.0, ge=0.0, description="Estimated base deal value")
    deal_age_days: int = Field(default=45, ge=0, description="Age of the deal in days")
    num_interactions: int = Field(default=12, ge=0, description="Total client interactions")
    days_since_last_interaction: int = Field(default=4, ge=0, description="Days since last activity")
    discount_percentage: float = Field(default=0.05, ge=0.0, le=1.0, description="Proposed discount percentage")

class PredictionResponse(BaseModel):
    opportunity_id: str
    opportunity_name: str
    close_probability: float
    forecasted_value: float
    is_anomalous: bool
    anomaly_reason: str
    anomaly_flags: dict
    next_best_action: str
    action_priority: str
    action_description: str
    recommendation_confidence: float

def enrich_opportunity_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Enriches a batch of opportunity records with model predictions, anomaly flags, and recommendations."""
    if feature_pipeline is None or opportunity_classifier is None or revenue_regressor is None or anomaly_detector is None:
        raise HTTPException(status_code=503, detail="Model artifacts are not loaded yet. Train the models first.")
        
    # 1. Transform features using the fitted pipeline
    X = feature_pipeline.transform(df)
    
    # 2. Predict win probability (XGBoost)
    close_probs = opportunity_classifier.predict_proba(X)[:, 1]
    
    # 3. Predict revenue (Random Forest)
    forecasted_revenues = revenue_regressor.predict(X)
    
    # Prepare enriched df
    df_enriched = df.copy()
    df_enriched["close_probability"] = [float(p) for p in close_probs]
    
    # Adjusted forecasted value = predicted contract revenue for won deals, capped at original value
    # (Random forest predicts actual_revenue from features, let's keep it bounded by deal_value)
    df_enriched["forecasted_value"] = [min(float(r), val) for r, val in zip(forecasted_revenues, df["deal_value"])]
    
    # 4. Detect anomalies (Z-scores)
    df_enriched = anomaly_detector.detect_anomalies(df_enriched)
    
    # 5. Generate recommendations
    df_enriched = recommendation_engine.enrich_dataframe(df_enriched)
    
    return df_enriched

@app.get("/api/health")
def health_check():
    """Returns the API health and model loading status."""
    status = "healthy"
    models_loaded = all(x is not None for x in [feature_pipeline, opportunity_classifier, revenue_regressor, anomaly_detector])
    if not models_loaded:
        status = "degraded (models not loaded)"
    return {"status": status, "models_loaded": models_loaded}

@app.get("/api/dashboard")
def get_dashboard_data():
    """Aggregates metrics, pipeline distributions, risk alerts, and forecast data for the dashboard."""
    active_csv = os.path.join(DATA_DIR, "crm_active.csv")
    if not os.path.exists(active_csv):
        raise HTTPException(status_code=404, detail="Active pipeline dataset not found. Please run data generator.")
        
    try:
        df_active = pd.read_csv(active_csv)
        df_enriched = enrich_opportunity_batch(df_active)
        
        # Aggregated Stats
        total_pipeline = float(df_enriched["deal_value"].sum())
        
        # Expected Revenue = Sum of (predicted prob * forecasted contract revenue)
        expected_revenue = float((df_enriched["close_probability"] * df_enriched["forecasted_value"]).sum())
        
        avg_prob = float(df_enriched["close_probability"].mean())
        deal_count = len(df_enriched)
        anomaly_count = int(df_enriched["is_anomalous"].sum())
        
        # 1. Stage Distribution (Counts and Value)
        stage_group = df_enriched.groupby("deal_stage")
        stages = ["Discovery", "Qualification", "Proposal", "Negotiation"]
        stage_dist = []
        for s in stages:
            if s in stage_group.groups:
                g = stage_group.get_group(s)
                stage_dist.append({
                    "stage": s,
                    "count": len(g),
                    "value": float(g["deal_value"].sum()),
                    "expected_value": float((g["deal_value"] * g["close_probability"]).sum())
                })
            else:
                stage_dist.append({"stage": s, "count": 0, "value": 0.0, "expected_value": 0.0})
                
        # 2. Industry Performance (Counts and Avg Probability)
        industry_group = df_enriched.groupby("industry")
        industry_perf = []
        for ind, g in industry_group:
            industry_perf.append({
                "industry": ind,
                "count": len(g),
                "value": float(g["deal_value"].sum()),
                "avg_probability": float(g["close_probability"].mean())
            })
            
        # 3. Anomaly Summary / Risk Highlights
        anomalies_only = df_enriched[df_enriched["is_anomalous"]].copy()
        anomalies_only = anomalies_only.sort_values(by="deal_value", ascending=False)
        anomaly_list = []
        for _, row in anomalies_only.head(10).iterrows():
            anomaly_list.append({
                "opportunity_id": row["opportunity_id"],
                "opportunity_name": row["opportunity_name"],
                "sales_rep": row["sales_rep"],
                "deal_value": float(row["deal_value"]),
                "deal_stage": row["deal_stage"],
                "anomaly_reason": row["anomaly_reason"],
                "next_best_action": row["next_best_action"],
                "action_priority": row["action_priority"]
            })
            
        # 4. Forecast vs Target over target close months (simulate based on pipeline dates)
        # We assign close months relative to creation + deal age + stage requirements
        months = ["June", "July", "August", "September", "October"]
        forecast_by_month = []
        # Distribute active expected revenue realistically across upcoming months
        np.random.seed(42)  # static distribution seed
        distribution_pcts = [0.15, 0.25, 0.35, 0.20, 0.05]
        targets = [total_pipeline * p * 0.45 for p in distribution_pcts]
        
        for i, m in enumerate(months):
            forecast_by_month.append({
                "month": m,
                "forecasted": float(expected_revenue * distribution_pcts[i] / 0.20),  # scaled
                "target": float(targets[i])
            })
            
        # 5. Rep Workloads
        rep_group = df_enriched.groupby("sales_rep")
        rep_workloads = []
        for rep, g in rep_group:
            rep_workloads.append({
                "sales_rep": rep,
                "deal_count": len(g),
                "pipeline_value": float(g["deal_value"].sum()),
                "expected_value": float((g["deal_value"] * g["close_probability"]).sum())
            })
            
        return {
            "summary": {
                "total_pipeline_value": total_pipeline,
                "expected_revenue": expected_revenue,
                "average_win_probability": avg_prob,
                "active_deal_count": deal_count,
                "anomaly_count": anomaly_count
            },
            "stage_distribution": stage_dist,
            "industry_performance": industry_perf,
            "anomalies": anomaly_list,
            "forecast_vs_target": forecast_by_month,
            "rep_workloads": rep_workloads
        }
    except Exception as e:
        logger.error(f"Error serving dashboard data: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.get("/api/opportunities", response_model=List[PredictionResponse])
def get_opportunities():
    """Returns the full active opportunity list enriched with probability predictions, anomalies, and action playbooks."""
    active_csv = os.path.join(DATA_DIR, "crm_active.csv")
    if not os.path.exists(active_csv):
        raise HTTPException(status_code=404, detail="Active pipeline dataset not found. Please run data generator.")
        
    try:
        df_active = pd.read_csv(active_csv)
        df_enriched = enrich_opportunity_batch(df_active)
        
        results = []
        for _, row in df_enriched.iterrows():
            results.append({
                "opportunity_id": row["opportunity_id"],
                "opportunity_name": row["opportunity_name"],
                "close_probability": float(row["close_probability"]),
                "forecasted_value": float(row["forecasted_value"]),
                "is_anomalous": bool(row["is_anomalous"]),
                "anomaly_reason": row["anomaly_reason"],
                "anomaly_flags": {
                    "neglect": bool(row["anomaly_neglect"]),
                    "stalled": bool(row["anomaly_stalled"]),
                    "discount": bool(row["anomaly_discount"]),
                    "value": bool(row["anomaly_value"])
                },
                "next_best_action": row["next_best_action"],
                "action_priority": row["action_priority"],
                "action_description": row["action_description"],
                "recommendation_confidence": float(row["recommendation_confidence"])
            })
        return results
    except Exception as e:
        logger.error(f"Error serving opportunities list: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

@app.post("/api/predict", response_model=PredictionResponse)
def predict_single_opportunity(opportunity: OpportunityInput):
    """Predicts metrics, detects anomalies, and generates recommendations for a single input opportunity."""
    try:
        # 1. Convert input to DataFrame
        row_dict = opportunity.dict()
        df_single = pd.DataFrame([row_dict])
        
        # 2. Enrich using batch function
        df_enriched = enrich_opportunity_batch(df_single)
        row_enriched = df_enriched.iloc[0]
        
        return {
            "opportunity_id": row_enriched["opportunity_id"],
            "opportunity_name": row_enriched["opportunity_name"],
            "close_probability": float(row_enriched["close_probability"]),
            "forecasted_value": float(row_enriched["forecasted_value"]),
            "is_anomalous": bool(row_enriched["is_anomalous"]),
            "anomaly_reason": row_enriched["anomaly_reason"],
            "anomaly_flags": {
                "neglect": bool(row_enriched["anomaly_neglect"]),
                "stalled": bool(row_enriched["anomaly_stalled"]),
                "discount": bool(row_enriched["anomaly_discount"]),
                "value": bool(row_enriched["anomaly_value"])
            },
            "next_best_action": row_enriched["next_best_action"],
            "action_priority": row_enriched["action_priority"],
            "action_description": row_enriched["action_description"],
            "recommendation_confidence": float(row_enriched["recommendation_confidence"])
        }
    except Exception as e:
        logger.error(f"Error predicting single opportunity: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal Server Error: {str(e)}")

# Mount the static frontend assets after all endpoints have been set up
frontend_dir = "frontend"
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")
else:
    logger.warning("Frontend directory not found. Static files will not be served.")
