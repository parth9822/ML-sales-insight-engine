import os
import random
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# Configuration Constants
INDUSTRIES = ["Technology", "Healthcare", "Finance", "Retail", "Manufacturing"]
LEAD_SOURCES = ["Inbound Web", "Outbound Campaign", "Referral", "Partner Network", "Trade Show"]
ACCOUNT_TIERS = ["Enterprise", "Mid-Market", "SMB"]
REPS = {
    "Emma Vance": {"win_rate_bias": 0.25, "avg_deal_size": 120000},
    "Alice Thorne": {"win_rate_bias": 0.10, "avg_deal_size": 95000},
    "Bob Jenkins": {"win_rate_bias": -0.05, "avg_deal_size": 75000},
    "Charlie Miller": {"win_rate_bias": -0.15, "avg_deal_size": 60000},
    "David Vance": {"win_rate_bias": -0.25, "avg_deal_size": 110000}
}
INDUSTRY_BIAS = {
    "Technology": 0.15,
    "Healthcare": 0.10,
    "Finance": 0.05,
    "Manufacturing": -0.05,
    "Retail": -0.15
}
STAGES_ACTIVE = ["Discovery", "Qualification", "Proposal", "Negotiation"]

def generate_base_opportunity(op_id, is_historical=True):
    """Generates a base opportunity record with realistic parameters."""
    rep_name = random.choice(list(REPS.keys()))
    rep_info = REPS[rep_name]
    
    industry = random.choice(INDUSTRIES)
    lead_source = random.choice(LEAD_SOURCES)
    account_tier = random.choice(ACCOUNT_TIERS)
    
    # Base value driven by rep profile and tier
    tier_multiplier = {"Enterprise": 2.5, "Mid-Market": 1.0, "SMB": 0.4}
    base_val = rep_info["avg_deal_size"] * tier_multiplier[account_tier]
    deal_value = float(np.random.normal(base_val, base_val * 0.25))
    deal_value = max(5000.0, round(deal_value, -2))  # minimum $5k, rounded to nearest 100
    
    # Interactions and timeline
    deal_age_days = random.randint(10, 150)
    
    # Interaction density depends on tier and random interest level
    interest_factor = np.random.uniform(0.5, 1.5)
    tier_density = {"Enterprise": 0.4, "Mid-Market": 0.25, "SMB": 0.15}
    base_interactions = int(deal_age_days * tier_density[account_tier] * interest_factor)
    num_interactions = max(1, base_interactions + random.randint(0, 5))
    
    # Recency of interaction
    days_since_last_interaction = int(np.random.exponential(scale=6.0))
    days_since_last_interaction = min(deal_age_days - 1, days_since_last_interaction)
    days_since_last_interaction = max(0, days_since_last_interaction)
    
    # Discount percentage
    # Enterprise deals get slightly higher discount offers
    base_discount = 0.05 if account_tier == "Enterprise" else 0.02
    discount_pct = float(np.clip(np.random.normal(base_discount, 0.08), 0.0, 0.35))
    discount_pct = round(discount_pct, 3)
    
    # Timestamps
    end_date = datetime.now() - timedelta(days=random.randint(1, 365))
    created_date = end_date - timedelta(days=deal_age_days)
    
    record = {
        "opportunity_id": op_id,
        "opportunity_name": f"{industry} Solution - Account {op_id.split('-')[1]}",
        "industry": industry,
        "lead_source": lead_source,
        "account_tier": account_tier,
        "sales_rep": rep_name,
        "deal_value": deal_value,
        "deal_age_days": deal_age_days,
        "num_interactions": num_interactions,
        "days_since_last_interaction": days_since_last_interaction,
        "discount_percentage": discount_pct,
        "created_date": created_date.strftime("%Y-%m-%d")
    }
    
    if is_historical:
        # Determine success using logistic probability
        # Log-odds of winning the deal
        log_odds = 0.2  # base log-odds
        log_odds += rep_info["win_rate_bias"] * 3.0
        log_odds += INDUSTRY_BIAS[industry] * 2.0
        
        # Engagement matters a lot
        interaction_density = num_interactions / (deal_age_days + 1)
        log_odds += (interaction_density - 0.25) * 4.0
        
        # Stagnation penalty (no contact recently)
        if days_since_last_interaction > 20:
            log_odds -= 2.5
        elif days_since_last_interaction < 5:
            log_odds += 0.8
            
        # Discount effect: moderate discount helps, extreme discount hurts (desperation)
        if 0.05 <= discount_pct <= 0.18:
            log_odds += 0.5
        elif discount_pct > 0.25:
            log_odds -= 1.5
            
        # Size penalty (huge deals are harder to close)
        if deal_value > 250000:
            log_odds -= 0.8
            
        # Convert log odds to probability
        prob = 1 / (1 + np.exp(-log_odds))
        is_won = 1 if np.random.rand() < prob else 0
        
        record["deal_stage"] = "Closed Won" if is_won == 1 else "Closed Lost"
        record["close_date"] = end_date.strftime("%Y-%m-%d")
        record["is_won"] = is_won
        
        # Regressed actual revenue (only realized if won)
        if is_won:
            # Won deals close near their value, adjusted by discount and negotiation noise
            actual_revenue = deal_value * (1.0 - discount_pct)
            actual_revenue = float(np.random.normal(actual_revenue, actual_revenue * 0.05))
            record["actual_revenue"] = round(actual_revenue, -2)
        else:
            record["actual_revenue"] = 0.0
    else:
        # Active deal
        # Stage is determined by deal age and progress
        if deal_age_days < 20:
            record["deal_stage"] = "Discovery"
        elif deal_age_days < 45:
            record["deal_stage"] = "Qualification"
        elif deal_age_days < 90:
            record["deal_stage"] = "Proposal"
        else:
            record["deal_stage"] = "Negotiation"
            
        record["close_date"] = None
        record["is_won"] = None
        record["actual_revenue"] = None
        
    return record

def generate_datasets(data_dir="data", num_historical=2000, num_active=200):
    """Generates and saves historical and active datasets."""
    os.makedirs(data_dir, exist_ok=True)
    
    logger.info("Generating historical deals dataset...")
    historical_records = [
        generate_base_opportunity(f"OP-{1000 + i}", is_historical=True)
        for i in range(num_historical)
    ]
    df_historical = pd.DataFrame(historical_records)
    
    logger.info("Generating active pipeline dataset...")
    active_records = [
        generate_base_opportunity(f"OP-{3000 + i}", is_historical=False)
        for i in range(num_active)
    ]
    df_active = pd.DataFrame(active_records)
    
    # Add some manual anomalies to active pipeline for testing the anomaly detector
    # Anomaly 1: A neglected massive deal (High value, very low interactions, high days since last contact)
    df_active.loc[0, "deal_value"] = 450000.0
    df_active.loc[0, "num_interactions"] = 2
    df_active.loc[0, "days_since_last_interaction"] = 35
    df_active.loc[0, "deal_age_days"] = 120
    df_active.loc[0, "deal_stage"] = "Negotiation"
    df_active.loc[0, "opportunity_name"] = "Neglected Mega Deal - Finance Corp"
    
    # Anomaly 2: Extreme discount on a small deal (Desperation)
    df_active.loc[1, "deal_value"] = 15000.0
    df_active.loc[1, "discount_percentage"] = 0.38
    df_active.loc[1, "num_interactions"] = 15
    df_active.loc[1, "deal_stage"] = "Negotiation"
    df_active.loc[1, "opportunity_name"] = "Desperate Discount - SMB Retailer"
    
    # Anomaly 3: Stalled deal (Ancient deal in Discovery stage)
    df_active.loc[2, "deal_value"] = 55000.0
    df_active.loc[2, "deal_age_days"] = 145
    df_active.loc[2, "deal_stage"] = "Discovery"
    df_active.loc[2, "num_interactions"] = 4
    df_active.loc[2, "days_since_last_interaction"] = 28
    df_active.loc[2, "opportunity_name"] = "Stalled Early Stage Opportunity"
    
    historical_path = os.path.join(data_dir, "crm_historical.csv")
    active_path = os.path.join(data_dir, "crm_active.csv")
    
    df_historical.to_csv(historical_path, index=False)
    df_active.to_csv(active_path, index=False)
    
    logger.info(f"Saved historical dataset to: {historical_path} ({len(df_historical)} records)")
    logger.info(f"Saved active dataset to: {active_path} ({len(df_active)} records)")

if __name__ == "__main__":
    generate_datasets()
