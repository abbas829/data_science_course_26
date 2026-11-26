# streamlit_app.py: Interactive Real Estate Valuation Dashboard.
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