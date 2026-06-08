import os
import sys
import argparse
import logging

# Set up logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(description="ML Sales Insight Engine - Orchestration Launcher")
    parser.add_argument("--generate", action="store_true", help="Generate synthetic CRM datasets")
    parser.add_argument("--train", action="store_true", help="Run ML model training and serialization")
    parser.add_argument("--serve", action="store_true", help="Start FastAPI backend & frontend server")
    
    args = parser.parse_args()
    
    # If no flags are provided, run the full pipeline (generate -> train -> serve)
    run_all = not (args.generate or args.train or args.serve)
    
    data_dir = "data"
    models_dir = "models"
    
    # Step 1: Generate CRM Data
    if args.generate or run_all:
        logger.info("=== STEP 1: Running CRM Data Generator ===")
        try:
            from src.data_generator import generate_datasets
            generate_datasets(data_dir=data_dir)
        except Exception as e:
            logger.error(f"Failed to generate datasets: {str(e)}")
            sys.exit(1)
            
    # Step 2: Train ML Models
    if args.train or run_all:
        logger.info("=== STEP 2: Running ML Model Training Pipeline ===")
        # Check if dataset exists
        historical_csv = os.path.join(data_dir, "crm_historical.csv")
        if not os.path.exists(historical_csv):
            logger.error(f"Missing historical data: {historical_csv}. Generating data first...")
            from src.data_generator import generate_datasets
            generate_datasets(data_dir=data_dir)
            
        try:
            from src.train import train_and_evaluate
            train_and_evaluate(data_path=historical_csv, models_dir=models_dir)
        except Exception as e:
            logger.error(f"Failed to complete model training: {str(e)}")
            sys.exit(1)
            
    # Step 3: Serve FastAPI Application
    if args.serve or run_all:
        logger.info("=== STEP 3: Starting FastAPI API & Dashboard Server ===")
        # Verify model artifacts exist
        pipeline_path = os.path.join(models_dir, "feature_pipeline.joblib")
        classifier_path = os.path.join(models_dir, "opportunity_classifier.joblib")
        regressor_path = os.path.join(models_dir, "revenue_regressor.joblib")
        detector_path = os.path.join(models_dir, "anomaly_detector.joblib")
        
        if not all(os.path.exists(p) for p in [pipeline_path, classifier_path, regressor_path, detector_path]):
            logger.error("Model artifacts are missing! Training models first...")
            historical_csv = os.path.join(data_dir, "crm_historical.csv")
            from src.train import train_and_evaluate
            train_and_evaluate(data_path=historical_csv, models_dir=models_dir)
            
        import uvicorn
        logger.info("Server starting at http://127.0.0.1:8000")
        uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=True)

if __name__ == "__main__":
    # Ensure src directory is in path
    sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
    main()
