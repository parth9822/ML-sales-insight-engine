import os
import logging
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_squared_error, mean_absolute_error, r2_score
)
from xgboost import XGBClassifier
import joblib

# Import custom feature pipeline
from features import CRMSalesFeaturePipeline

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def train_and_evaluate(data_path="data/crm_historical.csv", models_dir="models"):
    """Loads data, trains opportunity detection and revenue forecasting models, and serializes them."""
    os.makedirs(models_dir, exist_ok=True)
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Historical dataset not found at {data_path}. Please run data_generator.py first.")
        
    logger.info(f"Loading historical CRM data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # ----------------------------------------------------
    # 1. Feature Engineering & Split
    # ----------------------------------------------------
    # Train / Test split
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df["is_won"])
    
    # Fit feature pipeline on training set
    pipeline = CRMSalesFeaturePipeline()
    pipeline.fit(df_train)
    
    # Transform training and testing datasets
    X_train = pipeline.transform(df_train)
    X_test = pipeline.transform(df_test)
    
    y_train_cls = df_train["is_won"].values
    y_test_cls = df_test["is_won"].values
    
    # Save feature pipeline
    pipeline_path = os.path.join(models_dir, "feature_pipeline.joblib")
    pipeline.save(pipeline_path)
    
    # Fit and save anomaly detector
    from anomaly_detection import CRMAnomalyDetector
    detector = CRMAnomalyDetector()
    detector.fit(df_train)
    detector_path = os.path.join(models_dir, "anomaly_detector.joblib")
    detector.save(detector_path)
    
    # ----------------------------------------------------
    # 2. Opportunity Detection: XGBoost Classifier
    # ----------------------------------------------------
    logger.info("Training XGBoost Classifier for Opportunity Detection...")
    
    xgb = XGBClassifier(
        eval_metric="logloss",
        random_state=42,
        use_label_encoder=False
    )
    
    cls_param_grid = {
        "max_depth": [3, 4, 5],
        "learning_rate": [0.03, 0.07, 0.15],
        "n_estimators": [50, 80, 120],
        "subsample": [0.8, 1.0]
    }
    
    grid_cls = GridSearchCV(
        estimator=xgb,
        param_grid=cls_param_grid,
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=1
    )
    grid_cls.fit(X_train, y_train_cls)
    
    best_classifier = grid_cls.best_estimator_
    logger.info(f"Best XGBoost Hyperparameters: {grid_cls.best_params_}")
    
    # Evaluate Classifier
    y_pred_cls = best_classifier.predict(X_test)
    y_prob_cls = best_classifier.predict_proba(X_test)[:, 1]
    
    cls_metrics = {
        "accuracy": accuracy_score(y_test_cls, y_pred_cls),
        "precision": precision_score(y_test_cls, y_pred_cls),
        "recall": recall_score(y_test_cls, y_pred_cls),
        "f1": f1_score(y_test_cls, y_pred_cls),
        "roc_auc": roc_auc_score(y_test_cls, y_prob_cls)
    }
    
    logger.info("\n--- Opportunity Classifier (XGBoost) Metrics ---")
    for k, v in cls_metrics.items():
        logger.info(f"{k.capitalize()}: {v:.4f}")
        
    # Serialize classifier
    cls_path = os.path.join(models_dir, "opportunity_classifier.joblib")
    joblib.dump(best_classifier, cls_path)
    logger.info(f"Saved classifier to: {cls_path}")
    
    # ----------------------------------------------------
    # 3. Revenue Forecasting: Random Forest Regressor
    # ----------------------------------------------------
    # Revenue is forecasted only for won opportunities.
    logger.info("Training Random Forest Regressor for Revenue Forecasting...")
    
    # Filter only closed won deals
    train_won_idx = df_train["is_won"] == 1
    test_won_idx = df_test["is_won"] == 1
    
    X_train_reg = X_train[train_won_idx]
    y_train_reg = df_train.loc[train_won_idx, "actual_revenue"].values
    
    X_test_reg = X_test[test_won_idx]
    y_test_reg = df_test.loc[test_won_idx, "actual_revenue"].values
    
    rf = RandomForestRegressor(random_state=42)
    
    reg_param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [6, 10, 14],
        "min_samples_split": [2, 5, 10]
    }
    
    grid_reg = GridSearchCV(
        estimator=rf,
        param_grid=reg_param_grid,
        cv=5,
        scoring="neg_root_mean_squared_error",
        n_jobs=-1,
        verbose=1
    )
    grid_reg.fit(X_train_reg, y_train_reg)
    
    best_regressor = grid_reg.best_estimator_
    logger.info(f"Best Random Forest Regressor Hyperparameters: {grid_reg.best_params_}")
    
    # Evaluate Regressor
    y_pred_reg = best_regressor.predict(X_test_reg)
    
    # Baselines: predict the average historical won actual revenue
    # (Typical naive baseline in forecasting is the historic mean)
    baseline_pred = np.full_like(y_test_reg, fill_value=np.mean(y_train_reg))
    
    # Compute RMSE
    model_rmse = np.sqrt(mean_squared_error(y_test_reg, y_pred_reg))
    baseline_rmse = np.sqrt(mean_squared_error(y_test_reg, baseline_pred))
    
    # Calculate percentage improvement
    rmse_improvement = ((baseline_rmse - model_rmse) / baseline_rmse) * 100
    
    reg_metrics = {
        "rmse": model_rmse,
        "mae": mean_absolute_error(y_test_reg, y_pred_reg),
        "r2": r2_score(y_test_reg, y_pred_reg),
        "baseline_rmse": baseline_rmse,
        "rmse_improvement_pct": rmse_improvement
    }
    
    logger.info("\n--- Revenue Forecasting (Random Forest) Metrics ---")
    logger.info(f"Model RMSE: {reg_metrics['rmse']:.2f}")
    logger.info(f"Baseline RMSE: {reg_metrics['baseline_rmse']:.2f}")
    logger.info(f"RMSE Improvement: {reg_metrics['rmse_improvement_pct']:.2f}% (Target: ~22%)")
    logger.info(f"Model MAE: {reg_metrics['mae']:.2f}")
    logger.info(f"R² Score: {reg_metrics['r2']:.4f}")
    
    # Serialize regressor
    reg_path = os.path.join(models_dir, "revenue_regressor.joblib")
    joblib.dump(best_regressor, reg_path)
    logger.info(f"Saved regressor to: {reg_path}")
    
    # Return metrics for confirmation
    return cls_metrics, reg_metrics

if __name__ == "__main__":
    train_and_evaluate()
