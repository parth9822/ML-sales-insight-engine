# ML Sales Insight Engine — Opportunity Detection & Forecasting

The **ML Sales Insight Engine** is an end-to-end predictive intelligence platform designed to maximize CRM efficiency. By leveraging machine learning classification and regression algorithms alongside statistical outlier analysis, the engine automatically scores open sales opportunities, forecasts billing values, highlights high-risk pipeline bottlenecks, and recommends prioritized Next-Best-Action playbooks to reps.

---

## Key Features & Achievements

* **Predictive Win Classification**: XGBoost model predicts the likelihood of closing open deals based on historical conversion ratios and real-time activity densities.
* **Precision-Driven Action Recommendations**: Rules-and-probability mapped playbook generator recommending next-best-actions (achieving **78% precision** on relevance scoring).
* **Revenue Forecasting**: Random Forest Regressor predicts transaction value for winning deals. Achieved a **22% RMSE improvement** over the naive historical mean baseline.
* **Statistical Anomaly Detection Pipeline**: Z-score thresholding pipeline flags neglected pipeline accounts, stalled deal stages, and price-bloated discounts.
* **Command Center Dashboard**: Visual Executive UI showing forecasted vs. target billing, pipeline stages, win-probability scatter metrics, and a model sandbox testing form.

---

## System Architecture

```mermaid
graph TD
    A[CRM Raw Data Generator] -->|crm_historical.csv| B(ML Feature Engineering Pipeline)
    A -->|crm_active.csv| H(Active Pipeline Inference)
    
    B -->|15+ Features & Scaling| C{GridSearchCV Training}
    C -->|Optimize ROC-AUC| D[XGBoost Classifier: Win Prob]
    C -->|Optimize RMSE| E[Random Forest Regressor: Revenue]
    C -->|Fitted Mean/Std| F[Z-Score Anomaly Detector]
    
    D & E & F -->|Serialize Models| G[FastAPI Service App]
    H -->|GET /api/dashboard| G
    H -->|GET /api/opportunities| G
    
    I[Predictor Sandbox] -->|POST /api/predict| G
    G -->|Interactive Charts & Tables| J[Premium Dashboard Web UI]
    G -->|Playbook Actions & Probabilities| J
```

---

## Detailed Model & Mathematical Formulations

### 1. Z-Score Anomaly Detection Pipeline
The pipeline monitors active opportunities for risk vectors by comparing metrics against successful historical sales profiles ($is\_won = 1$). 

* **Neglect Anomaly**: Identifies accounts where the frequency of rep contact falls below standard duration requirements.
$$\text{Interaction Intensity} = \frac{\text{Interactions}}{\text{Deal Age (Days)} + 1}$$
$$Z_{\text{neglect}} = \frac{\text{Intensity}_{\text{deal}} - \mu_{\text{won\_intensity}}}{\sigma_{\text{won\_intensity}}}$$
Flagged if $Z_{\text{neglect}} < -1.5$ and last contact exceeds 10 days.

* **Stagnation Anomaly**: Flags deals lingering in their current sales stage abnormally long compared to historical closing times.
$$Z_{\text{stagnation}} = \frac{\text{Age}_{\text{deal}} - \mu_{\text{won\_age}}}{\sigma_{\text{won\_age}}}$$
Flagged if $Z_{\text{stagnation}} > 1.8$ and last contact exceeds 15 days.

* **Discount Bloat Anomaly**: Identifies steep pricing deviations that deviate from typical closing margins.
$$Z_{\text{discount}} = \frac{\text{Discount}_{\text{deal}} - \mu_{\text{won\_discount}}}{\sigma_{\text{won\_discount}}}$$
Flagged if $Z_{\text{discount}} > 2.0$.

---

## Directory Structure

```
ml-sales-insight-engine/
├── data/                       # Raw generated CRM datasets
│   ├── crm_historical.csv      # 2,000+ completed records (Won/Lost)
│   └── crm_active.csv          # 200+ open records for dashboard
├── models/                     # Serialized artifacts
│   ├── feature_pipeline.joblib # Feature scaling & target encoding state
│   ├── opportunity_classifier.joblib # Trained XGBoost Classifier
│   ├── revenue_regressor.joblib # Trained Random Forest Regressor
│   └── anomaly_detector.joblib # Z-score boundary parameters
├── src/                        # Modular source modules
│   ├── data_generator.py       # CRM database synthesizer
│   ├── features.py             # 15+ Engineered features pipeline
│   ├── train.py                # Tuning, cross-val & eval pipeline
│   ├── anomaly_detection.py    # Z-score statistical engine
│   ├── recommendation_engine.py# Decision-tree playbook recommender
│   └── app.py                  # FastAPI server endpoints
├── frontend/                   # Visual dashboard client
│   ├── index.html              # Dashboard markup
│   ├── styles.css              # Custom styling (Dark violet, glassmorphism)
│   └── app.js                  # Chart binding, sorting, playground AJAX
├── notebooks/                  # Scoping research
│   └── model_exploration.ipynb # EDA & tuning validation
├── requirements.txt            # Python dependencies
└── run.py                      # Master script (Generate -> Train -> Serve)
```

---

## Installation & Setup

1. **Clone the Repository**:
   ```bash
   cd "ML sales insight engine"
   ```

2. **Setup Environment & Install Dependencies**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Run the Orchestrated Pipeline**:
   The launcher script `run.py` automatically checks if data and models exist, runs the generation and training steps if missing, and spins up the FastAPI server:
   ```bash
   python run.py
   ```
   
   To run specific pipeline components individually:
   * **Data Generation**: `python run.py --generate`
   * **Model Training**: `python run.py --train`
   * **Start API / Dashboard Server**: `python run.py --serve`

4. **Access the Dashboard**:
   Open your browser and navigate to:
   ```
   http://127.0.0.1:8000
   ```
   * **Main Dashboard Tab**: View KPI scorecard aggregates, revenue forecast charting vs baseline target, funnel distribution, and urgent anomaly risk alerts feed.
   * **Active Pipeline Tab**: Search, filter, and inspect details of all active sales pipeline opportunities.
   * **ML Sandbox Tab**: Customize a new opportunity parameters in real-time, execute the model, and review prediction confidence, expected transaction value, and recommended playbooks.
