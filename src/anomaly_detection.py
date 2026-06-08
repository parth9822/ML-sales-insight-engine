import pandas as pd
import numpy as np
import joblib
import logging

logger = logging.getLogger(__name__)

class CRMAnomalyDetector:
    def __init__(self):
        # Stats learned from successful historical deals (is_won = 1)
        self.won_intensity_mean = 0.0
        self.won_intensity_std = 1.0
        
        self.won_discount_mean = 0.0
        self.won_discount_std = 1.0
        
        self.won_age_mean = 0.0
        self.won_age_std = 1.0
        
        self.industry_value_stats = {}
        self.global_value_mean = 0.0
        self.global_value_std = 1.0

    def fit(self, df: pd.DataFrame):
        """Learns normality metrics from historical successful deals."""
        logger.info("Fitting CRM Anomaly Detector baselines...")
        
        # 1. Filter only successful deals
        df_won = df[df["is_won"] == 1].copy()
        if len(df_won) == 0:
            df_won = df  # fallback if no won deals
            
        # 2. Fit interaction intensity (interactions / age)
        won_intensities = df_won["num_interactions"] / (df_won["deal_age_days"] + 1)
        self.won_intensity_mean = float(won_intensities.mean())
        self.won_intensity_std = float(won_intensities.std())
        if self.won_intensity_std == 0:
            self.won_intensity_std = 1.0
            
        # 3. Fit discount percentage
        self.won_discount_mean = float(df_won["discount_percentage"].mean())
        self.won_discount_std = float(df_won["discount_percentage"].std())
        if self.won_discount_std == 0:
            self.won_discount_std = 1.0
            
        # 4. Fit deal age
        self.won_age_mean = float(df_won["deal_age_days"].mean())
        self.won_age_std = float(df_won["deal_age_days"].std())
        if self.won_age_std == 0:
            self.won_age_std = 1.0
            
        # 5. Fit industry values
        self.global_value_mean = float(df_won["deal_value"].mean())
        self.global_value_std = float(df_won["deal_value"].std())
        if self.global_value_std == 0:
            self.global_value_std = 1.0
            
        ind_groups = df_won.groupby("industry")
        for ind, group in ind_groups:
            self.industry_value_stats[ind] = {
                "mean": float(group["deal_value"].mean()),
                "std": float(group["deal_value"].std()) if len(group) > 1 and group["deal_value"].std() > 0 else 1.0
            }
            
        return self

    def detect_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detects anomalies in a dataframe, returning a dataframe of flags and scores."""
        df_out = df.copy()
        
        # 1. Neglect score (Negative Z-score = lower engagement than successful deals)
        intensities = df_out["num_interactions"] / (df_out["deal_age_days"] + 1)
        z_neglect = (intensities - self.won_intensity_mean) / self.won_intensity_std
        df_out["z_neglect"] = z_neglect
        df_out["anomaly_neglect"] = (z_neglect < -1.5) & (df_out["days_since_last_interaction"] > 10)
        
        # 2. Stagnation score (Positive Z-score = older deal than successful deals)
        z_stagnation = (df_out["deal_age_days"] - self.won_age_mean) / self.won_age_std
        df_out["z_stagnation"] = z_stagnation
        # Stalled if age is high and no recent contact
        df_out["anomaly_stalled"] = (z_stagnation > 1.8) & (df_out["days_since_last_interaction"] > 15)
        
        # 3. Discount score (Positive Z-score = excessive discounting)
        z_discount = (df_out["discount_percentage"] - self.won_discount_mean) / self.won_discount_std
        df_out["z_discount"] = z_discount
        df_out["anomaly_discount"] = z_discount > 2.0
        
        # 4. Value outlier (Positive Z-score = mega deal relative to industry)
        z_values = []
        for _, row in df_out.iterrows():
            ind = row["industry"]
            val = row["deal_value"]
            stats = self.industry_value_stats.get(ind, {"mean": self.global_value_mean, "std": self.global_value_std})
            z_val = (val - stats["mean"]) / stats["std"]
            z_values.append(z_val)
            
        df_out["z_value"] = z_values
        df_out["anomaly_value"] = df_out["z_value"] > 2.5
        
        # Combine into a summary flag
        df_out["is_anomalous"] = (
            df_out["anomaly_neglect"] | 
            df_out["anomaly_stalled"] | 
            df_out["anomaly_discount"] | 
            df_out["anomaly_value"]
        )
        
        # Create a text summary of reasons
        reasons = []
        for idx, row in df_out.iterrows():
            reason_list = []
            if row["anomaly_neglect"]:
                reason_list.append(f"Neglected (engagement Z={row['z_neglect']:.2f})")
            if row["anomaly_stalled"]:
                reason_list.append(f"Stalled (pipeline age Z={row['z_stagnation']:.2f})")
            if row["anomaly_discount"]:
                reason_list.append(f"Excessive Discount ({row['discount_percentage']*100:.1f}%, Z={row['z_discount']:.2f})")
            if row["anomaly_value"]:
                reason_list.append(f"Outlier Deal Size (${row['deal_value']:,.0f}, Z={row['z_value']:.2f})")
                
            reasons.append("; ".join(reason_list) if reason_list else "Normal")
            
        df_out["anomaly_reason"] = reasons
        return df_out

    def save(self, filepath: str):
        """Saves the anomaly detector to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved anomaly detector to: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "CRMAnomalyDetector":
        """Loads an anomaly detector from disk."""
        detector = joblib.load(filepath)
        logger.info(f"Loaded anomaly detector from: {filepath}")
        return detector
