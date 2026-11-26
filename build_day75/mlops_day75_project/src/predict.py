# predict.py: Standalone prediction service using serialized pipeline.
from pathlib import Path
import json
import joblib
import pandas as pd
from validation import FeatureSchemaValidator

class HousePricePredictor:
    def __init__(self, artifact_dir: Path):
        self.artifact_dir = artifact_dir
        self.pipeline_path = artifact_dir / "house_price_pipeline.joblib"
        self.metadata_path = artifact_dir / "house_price_metadata.json"
        
        with open(self.metadata_path, "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
            
        self.expected_features = self.metadata["feature_columns"]
        self.validator = FeatureSchemaValidator(self.expected_features)
        self.pipeline = joblib.load(self.pipeline_path)

    def predict(self, input_df: pd.DataFrame) -> pd.DataFrame:
        is_valid, errors = self.validator.validate(input_df)
        if not is_valid:
            raise ValueError(f"Input validation failed: {'; '.join(errors)}")
            
        clean_df = input_df[self.expected_features].copy()
        preds = self.pipeline.predict(clean_df)
        
        output_df = input_df.copy()
        output_df["predicted_price"] = preds.round(2)
        return output_df