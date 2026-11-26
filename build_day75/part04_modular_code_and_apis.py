"""part04_modular_code_and_apis.py
Sections 11, 12, and 13:
- Section 11: Separating Training and Inference Code
- Section 12: Real-Time Inference and REST APIs (FastAPI & Pydantic)
- Section 13: Embedded Application Deployment with Streamlit
"""

def get_cells():
    cells = []

    # Section 11: Separating Training and Inference Code
    cells.append(("markdown", """# SECTION 11 — Separate Training and Inference Code

### 11.1 The Imperative of Separation of Concerns
In notebook development, data ingestion, hyperparameter tuning, model training, evaluation, and inference frequently coexist in adjacent cells. 

In enterprise software engineering, **training code and inference code must be strictly decoupled**:
- **Training Code (`src/train.py`):** Heavyweight, compute-intensive, executed infrequently (weekly, monthly, or on-demand). Requires training dependencies, cross-validation engines, hyperparameter search libraries, and raw training databases.
- **Inference Code (`src/predict.py`):** Lightweight, latency-critical, executed continuously (thousands of times per second). Requires only the serialized pipeline artifact, lightweight validation logic, and runtime scoring dependencies.
- **Validation Logic (`src/validation.py`):** Shared contract that governs incoming data schemas, boundary checks, and feature definitions.

### 11.2 Standard Production Repository Architecture
```text
mlops_day75_project/
│
├── data/                                 # Versioned data inputs and batch outputs
│   ├── synthetic_house_prices.csv
│   ├── house_price_batch_input.csv
│   └── house_price_batch_predictions.csv
│
├── artifacts/                            # Immutable serialized models & metadata
│   ├── house_price_pipeline.joblib
│   └── house_price_metadata.json
│
├── reports/                              # Automated evaluation reports & audit logs
│   └── evaluation_report.json
│
├── src/                                  # Modular production source code
│   ├── __init__.py
│   ├── validation.py                     # Schema validation & boundary enforcement
│   ├── train.py                          # Training, evaluation & artifact export
│   └── predict.py                        # Standalone inference service
│
├── tests/                                # Automated test suite (unit, integration)
│   ├── __init__.py
│   └── test_prediction.py
│
├── requirements.txt                      # Pinned production dependencies
├── README.md                             # Operational service documentation
└── .gitignore                            # Excludes caches, large raw data, secrets
```
"""))

    # Section 11 Code: Writing out modular source files
    cells.append(("code", '''# ==============================================================================
# SECTION 11: REFACTORING INTO MODULAR PRODUCTION CODE
# ==============================================================================

from pathlib import Path

SRC_DIR = Path("mlops_day75_project") / "src"
TESTS_DIR = Path("mlops_day75_project") / "tests"

# ------------------------------------------------------------------------------
# 1. src/validation.py: Defensive Schema and Boundary Enforcement
# ------------------------------------------------------------------------------
validation_py_code = """# validation.py: Schema contracts and boundary checks for ML inference.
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
"""
with open(SRC_DIR / "validation.py", "w", encoding="utf-8") as f:
    f.write(validation_py_code.strip())

# ------------------------------------------------------------------------------
# 2. src/predict.py: Lightweight Standalone Inference Engine
# ------------------------------------------------------------------------------
predict_py_code = """# predict.py: Standalone prediction service using serialized pipeline.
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
"""
with open(SRC_DIR / "predict.py", "w", encoding="utf-8") as f:
    f.write(predict_py_code.strip())

print(f"Generated modular production module: {(SRC_DIR / 'validation.py').resolve()}")
print(f"Generated modular production module: {(SRC_DIR / 'predict.py').resolve()}")
'''))

    # Section 12: Real-Time Inference and REST APIs
    cells.append(("markdown", """# SECTION 12 — Real-Time Inference and REST APIs

### 12.1 Web Service Foundations for Real-Time Inference
A **REST API** (Representational State Transfer Application Programming Interface) allows external microservices, web apps, and mobile clients to communicate with an ML model over standard HTTP networking.

#### Essential HTTP Concepts
- **HTTP Methods:**
  - `GET`: Safe, idempotent retrieval requests (used for API status `/health` or metadata `/version`).
  - `POST`: Submitting data payloads to the server for processing (used for `/predict` where feature values are sent in the request body).
- **Request Body & JSON:** The client packages features as a JSON dictionary (e.g., `{"area_sqft": 2400.0, "bedrooms": 3, ...}`).
- **HTTP Status Codes:**
  - `200 OK`: Request succeeded; prediction payload returned.
  - `400 Bad Request`: Client submitted malformed JSON or illegal feature combinations.
  - `422 Unprocessable Entity`: Request body violates Pydantic schema validation (e.g., negative area).
  - `500 Internal Server Error`: Unhandled server-side crash during model execution.

### 12.2 Modern ML Serving with FastAPI and Pydantic
**FastAPI** is the modern standard for Python ML serving because:
1. **Pydantic Data Contracts:** Automatic runtime validation and parsing of request payloads.
2. **Asynchronous Concurrency:** Built on `uvicorn` and `Starlette`, enabling high I/O throughput.
3. **Interactive Documentation:** Automatically generates interactive OpenAPI (Swagger) documentation at `/docs`.
"""))

    # Section 12 Code: FastAPI Application and Simulation
    cells.append(("code", '''# ==============================================================================
# SECTION 12: PRODUCTION REST API SPECIFICATION (FASTAPI)
# ==============================================================================

# Complete production-ready FastAPI application script (saved to src/app.py)
api_app_code = """# app.py: Production FastAPI service for House Price Prediction.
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
"""
with open(SRC_DIR / "app.py", "w", encoding="utf-8") as f:
    f.write(api_app_code.strip())

print(f"Generated complete production FastAPI service: {(SRC_DIR / 'app.py').resolve()}")

# ------------------------------------------------------------------------------
# Standalone Simulation of API Request Lifecycle
# ------------------------------------------------------------------------------
# We simulate how FastAPI processes an incoming JSON payload in pure Python
synthetic_client_payload = {
    "area_sqft": 2450.0,
    "bedrooms": 4,
    "bathrooms": 2.5,
    "age_years": 5.0,
    "distance_to_city_km": 12.0,
    "location": "Suburban",
    "property_type": "Single Family"
}

def simulate_api_predict(payload_dict: dict, pipeline_model, expected_cols) -> dict:
    """Simulates the end-to-end FastAPI endpoint logic."""
    # Input validation (simulating Pydantic schema check)
    if payload_dict.get("area_sqft", 0) <= 0:
        return {"status_code": 422, "error": "area_sqft must be strictly positive"}
    
    # DataFrame conversion
    df_single = pd.DataFrame([payload_dict])
    pred_val = pipeline_model.predict(df_single[expected_cols])[0]
    
    return {
        "status_code": 200,
        "response": {
            "predicted_price": round(float(pred_val), 2),
            "model_version": "1.0.0",
            "status": "success"
        }
    }

api_sim_result = simulate_api_predict(synthetic_client_payload, reloaded_pipeline, house_features)
print("\\nSimulation of Real-Time API POST /predict:")
print(f"  HTTP Status Code : {api_sim_result['status_code']}")
print(f"  Response Body    : {json.dumps(api_sim_result['response'], indent=2)}")
'''))

    # Section 13: Embedded Application Deployment with Streamlit
    cells.append(("markdown", """# SECTION 13 — Streamlit Deployment Concepts

### 13.1 Interactive Machine Learning Dashboards with Streamlit
**Streamlit** enables rapid development of interactive data science applications. However, using Streamlit with machine learning models requires careful operational design:
1. **The `@st.cache_resource` Pattern:** Streamlit reruns the entire Python script from top to bottom on every user interaction (slider movement, dropdown selection). Calling `joblib.load()` on every rerun would cause unacceptable latency and memory fragmentation. Decorating the loading function with `@st.cache_resource` ensures the serialized pipeline is loaded into memory exactly once and shared across all user sessions.
2. **Defensive Schema Mirroring:** UI widgets must strictly match the data types, feature names, and categorical options expected by the training pipeline.
"""))

    # Section 13 Code: Streamlit Application Code
    cells.append(("code", '''# ==============================================================================
# SECTION 13: INTERACTIVE STREAMLIT APPLICATION CODE
# ==============================================================================

streamlit_app_code = """# streamlit_app.py: Interactive Real Estate Valuation Dashboard.
from pathlib import Path
import json
import joblib
import pandas as pd
import streamlit as st

# 1. Page Configuration
st.set_page_config(page_title="Real Estate AI Valuation", layout="centered")

st.title("🏡 Real Estate Valuation Engine")
st.markdown("Enter property characteristics below to generate a production model valuation.")

# 2. Cached Resource Loader (Loads model ONCE into shared memory)
@st.cache_resource
def load_model_and_metadata():
    artifact_dir = Path("mlops_day75_project") / "artifacts"
    pipeline = joblib.load(artifact_dir / "house_price_pipeline.joblib")
    with open(artifact_dir / "house_price_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    return pipeline, metadata

try:
    pipeline, metadata = load_model_and_metadata()
    st.sidebar.success(f"Loaded Model: v{metadata.get('model_version', '1.0.0')}")
    st.sidebar.info(f"Algorithm: {metadata.get('algorithm', 'Unknown')}")
except Exception as e:
    st.error(f"Failed to load model artifact: {e}")
    st.stop()

# 3. Interactive Input Form
with st.form("valuation_form"):
    col1, col2 = st.columns(2)
    with col1:
        area_sqft = st.number_input("Living Area (sqft)", min_value=500.0, max_value=8000.0, value=2200.0, step=50.0)
        bedrooms = st.selectbox("Bedrooms", options=[1, 2, 3, 4, 5], index=2)
        bathrooms = st.selectbox("Bathrooms", options=[1.0, 1.5, 2.0, 2.5, 3.0, 4.0], index=2)
        age_years = st.slider("Property Age (Years)", min_value=0.0, max_value=60.0, value=10.0, step=1.0)
        
    with col2:
        distance_to_city_km = st.number_input("Distance to City (km)", min_value=0.5, max_value=60.0, value=12.5, step=0.5)
        location = st.selectbox("Neighborhood Location", options=["Urban", "Suburban", "Rural"], index=1)
        property_type = st.selectbox("Property Type", options=["Single Family", "Townhouse", "Condo"], index=0)
        
    submitted = st.form_submit_button("Generate Valuation")

if submitted:
    input_payload = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "age_years": age_years,
        "distance_to_city_km": distance_to_city_km,
        "location": location,
        "property_type": property_type
    }])
    
    with st.spinner("Executing model inference..."):
        try:
            prediction = pipeline.predict(input_payload[metadata["feature_columns"]])[0]
            st.success(f"### Estimated Market Valuation: ${prediction:,.2f}")
            st.caption(f"Evaluated with model version {metadata['model_version']}")
        except Exception as err:
            st.error(f"Prediction failed: {err}")
"""
with open(SRC_DIR / "streamlit_app.py", "w", encoding="utf-8") as f:
    f.write(streamlit_app_code.strip())

print(f"Generated production Streamlit application: {(SRC_DIR / 'streamlit_app.py').resolve()}")
'''))

    return cells
