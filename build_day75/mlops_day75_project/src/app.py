# app.py: Production FastAPI service for House Price Prediction.
from pathlib import Path
import json
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field

# 1. Define strict Pydantic Request Schema
class PropertyFeaturesRequest(BaseModel):
    area_sqft: float = Field(..., gt=200, lt=10000, description="Gross living area in square feet")
    bedrooms: int = Field(..., ge=1, le=10, description="Number of bedrooms")
    bathrooms: float = Field(..., ge=1.0, le=8.0, description="Number of bathrooms")
    age_years: float = Field(..., ge=0.0, le=120.0, description="Age of structure in years")
    distance_to_city_km: float = Field(..., ge=0.0, le=100.0, description="Distance to city center in kilometers")
    location: str = Field(..., description="Urban, Suburban, or Rural")
    property_type: str = Field(..., description="Single Family, Townhouse, or Condo")

    class Config:
        schema_extra = {
            "example": {
                "area_sqft": 2250.0,
                "bedrooms": 3,
                "bathrooms": 2.5,
                "age_years": 12.0,
                "distance_to_city_km": 8.5,
                "location": "Suburban",
                "property_type": "Single Family"
            }
        }

# 2. Define Response Schema
class PredictionResponse(BaseModel):
    predicted_price: float
    model_version: str
    status: str

# 3. Initialize FastAPI App
app = FastAPI(
    title="House Price Valuation Service",
    description="Production-grade real-time inference API powered by scikit-learn and FastAPI.",
    version="1.0.0"
)

# 4. Load Model Pipeline at Startup (Cached in memory)
ARTIFACT_DIR = Path("mlops_day75_project") / "artifacts"
pipeline = None
metadata = None

@app.on_event("startup")
def load_serving_pipeline():
    global pipeline, metadata
    pipeline_path = ARTIFACT_DIR / "house_price_pipeline.joblib"
    meta_path = ARTIFACT_DIR / "house_price_metadata.json"
    
    if not pipeline_path.exists():
        raise RuntimeError(f"Pipeline artifact missing: {pipeline_path}")
        
    pipeline = joblib.load(pipeline_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

@app.get("/health", status_code=status.HTTP_200_OK)
def health_check():
    return {
        "status": "healthy",
        "model_loaded": pipeline is not None,
        "model_version": metadata.get("model_version", "unknown") if metadata else None
    }

@app.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_200_OK)
def predict_price(payload: PropertyFeaturesRequest):
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Model pipeline is not loaded."
        )
    try:
        # Convert Pydantic request to single-row DataFrame
        df_row = pd.DataFrame([payload.dict()])
        pred = pipeline.predict(df_row[metadata["feature_columns"]])[0]
        return PredictionResponse(
            predicted_price=round(float(pred), 2),
            model_version=metadata["model_version"],
            status="success"
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference execution failed: {str(exc)}"
        )