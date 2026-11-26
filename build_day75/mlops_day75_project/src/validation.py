# validation.py: Schema contracts and boundary checks for ML inference.
from typing import List, Tuple
import pandas as pd

class FeatureSchemaValidator:
    def __init__(self, expected_features: List[str]):
        self.expected_features = expected_features

    def validate(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        if not isinstance(df, pd.DataFrame):
            return False, ["Input is not a pandas DataFrame"]
        if df.empty:
            return False, ["Input DataFrame is empty"]
            
        missing = set(self.expected_features) - set(df.columns)
        if missing:
            return False, [f"Missing required feature columns: {sorted(list(missing))}"]
            
        return True, []