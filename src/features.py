import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import logging

logger = logging.getLogger(__name__)

class CRMSalesFeaturePipeline:
    def __init__(self):
        # Mappings learned from historical training data
        self.rep_stats = {}
        self.industry_stats = {}
        self.lead_source_stats = {}
        self.global_stats = {}
        
        # Scaling model
        self.scaler = StandardScaler()
        
        # Columns that will be used for modeling (final ordered list)
        self.feature_columns = [
            "deal_value",
            "deal_age_days",
            "num_interactions",
            "days_since_last_interaction",
            "discount_percentage",
            "deal_velocity",
            "interaction_intensity",
            "interaction_recency_ratio",
            "value_to_rep_avg_ratio",
            "value_to_industry_avg_ratio",
            "interactions_per_value",
            "rep_won_rate",
            "rep_avg_deal_value",
            "industry_won_rate",
            "industry_avg_deal_value",
            "lead_source_won_rate",
            "is_enterprise",
            "is_smb",
            "stalled_risk",
            "high_discount_risk"
        ]
        
    def fit(self, df: pd.DataFrame):
        """Fits historical/training stats, averages, and scalers."""
        logger.info("Fitting CRM Sales Feature Pipeline stats...")
        
        # 1. Learn overall global defaults for handling unseen categories at inference
        self.global_stats["win_rate"] = float(df["is_won"].mean())
        self.global_stats["deal_value"] = float(df["deal_value"].mean())
        self.global_stats["discount"] = float(df["discount_percentage"].mean())
        
        # 2. Learn sales rep statistics
        rep_groups = df.groupby("sales_rep")
        for rep, group in rep_groups:
            self.rep_stats[rep] = {
                "win_rate": float(group["is_won"].mean()),
                "avg_value": float(group["deal_value"].mean()),
                "deal_count": int(len(group))
            }
            
        # 3. Learn industry statistics
        ind_groups = df.groupby("industry")
        for ind, group in ind_groups:
            self.industry_stats[ind] = {
                "win_rate": float(group["is_won"].mean()),
                "avg_value": float(group["deal_value"].mean())
            }
            
        # 4. Learn lead source statistics
        ls_groups = df.groupby("lead_source")
        for ls, group in ls_groups:
            self.lead_source_stats[ls] = {
                "win_rate": float(group["is_won"].mean()),
                "avg_value": float(group["deal_value"].mean())
            }
            
        # 5. Extract features to fit scaler
        temp_features = self._extract_engineered_features(df)
        self.scaler.fit(temp_features[self.feature_columns])
        
        return self

    def _extract_engineered_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Helper to create all engineered features without applying scaler."""
        df_out = df.copy()
        
        # Basic numerical features
        df_out["deal_velocity"] = df_out["deal_value"] / (df_out["deal_age_days"] + 1)
        df_out["interaction_intensity"] = df_out["num_interactions"] / (df_out["deal_age_days"] + 1)
        df_out["interaction_recency_ratio"] = df_out["days_since_last_interaction"] / (df_out["deal_age_days"] + 1)
        
        # Apply target statistics based on fitted training mappings
        df_out["rep_won_rate"] = df_out["sales_rep"].map(lambda x: self.rep_stats.get(x, {}).get("win_rate", self.global_stats["win_rate"]))
        df_out["rep_avg_deal_value"] = df_out["sales_rep"].map(lambda x: self.rep_stats.get(x, {}).get("avg_value", self.global_stats["deal_value"]))
        
        df_out["industry_won_rate"] = df_out["industry"].map(lambda x: self.industry_stats.get(x, {}).get("win_rate", self.global_stats["win_rate"]))
        df_out["industry_avg_deal_value"] = df_out["industry"].map(lambda x: self.industry_stats.get(x, {}).get("avg_value", self.global_stats["deal_value"]))
        
        df_out["lead_source_won_rate"] = df_out["lead_source"].map(lambda x: self.lead_source_stats.get(x, {}).get("win_rate", self.global_stats["win_rate"]))
        
        # Multi-feature combinations
        df_out["value_to_rep_avg_ratio"] = df_out["deal_value"] / (df_out["rep_avg_deal_value"] + 1)
        df_out["value_to_industry_avg_ratio"] = df_out["deal_value"] / (df_out["industry_avg_deal_value"] + 1)
        df_out["interactions_per_value"] = df_out["num_interactions"] / ((df_out["deal_value"] / 1000) + 1)
        
        # Categorical indicators
        df_out["is_enterprise"] = df_out["account_tier"].map(lambda x: 1 if x == "Enterprise" else 0)
        df_out["is_smb"] = df_out["account_tier"].map(lambda x: 1 if x == "SMB" else 0)
        
        # Risk Flags
        df_out["stalled_risk"] = df_out["days_since_last_interaction"].map(lambda x: 1 if x > 30 else 0)
        df_out["high_discount_risk"] = df_out["discount_percentage"].map(lambda x: 1 if x > 0.25 else 0)
        
        return df_out

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transforms a dataframe using engineered features and scaling."""
        df_features = self._extract_engineered_features(df)
        
        # Select matching columns in exact sequence
        X_df = df_features[self.feature_columns]
        
        # Standard scale
        X_scaled = self.scaler.transform(X_df)
        
        return X_scaled

    def save(self, filepath: str):
        """Saves the pipeline instance to disk."""
        joblib.dump(self, filepath)
        logger.info(f"Saved feature pipeline to: {filepath}")

    @classmethod
    def load(cls, filepath: str) -> "CRMSalesFeaturePipeline":
        """Loads a pipeline instance from disk."""
        pipeline = joblib.load(filepath)
        logger.info(f"Loaded feature pipeline from: {filepath}")
        return pipeline
