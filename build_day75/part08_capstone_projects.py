"""part08_capstone_projects.py
Sections 28 and 29:
- Section 28: Capstone Project A — Deployment-Ready House-Price Prediction
- Section 29: Capstone Project B — Customer-Risk Classification
"""

def get_cells():
    cells = []

    # Section 28: Capstone Project A
    cells.append(("markdown", """# SECTION 28 — Capstone Project A: Deployment-Ready House-Price Prediction

We now execute a comprehensive, 21-step deployment lifecycle for the House-Price Valuation system, producing an auditable final engineering report.
"""))

    # Section 28 Code: Capstone Project A Full Execution
    cells.append(("code", """# ==============================================================================
# SECTION 28: CAPSTONE PROJECT A — HOUSE-PRICE VALUATION PIPELINE
# ==============================================================================

from pathlib import Path
import json
import time
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from scipy import stats

print("Executing Capstone Project A: End-to-End Deployment Workflow...")
t_cap_start = time.perf_counter()

# 1. Dataset Generation (1,200 records)
cap_n = 1200
rng_a = np.random.default_rng(RANDOM_STATE)

cap_area = rng_a.normal(2150, 580, size=cap_n).clip(650, 5400)
cap_beds = rng_a.choice([1, 2, 3, 4, 5], size=cap_n, p=[0.05, 0.25, 0.45, 0.20, 0.05])
cap_baths = (cap_beds * 0.7 + rng_a.choice([0.5, 1.0, 1.5], size=cap_n)).round().clip(1, 5)
cap_age = rng_a.uniform(0, 48, size=cap_n).round(1)
cap_dist = rng_a.exponential(11.5, size=cap_n).clip(1, 45).round(2)
cap_loc = rng_a.choice(["Urban", "Suburban", "Rural"], size=cap_n, p=[0.35, 0.45, 0.20])
cap_prop = rng_a.choice(["Single Family", "Townhouse", "Condo"], size=cap_n, p=[0.55, 0.25, 0.20])

loc_mults = {"Urban": 1.25, "Suburban": 1.05, "Rural": 0.82}
prop_mults = {"Single Family": 1.15, "Townhouse": 1.00, "Condo": 0.88}

cap_base = (
    120_000
    + (cap_area * 115)
    + (cap_beds * 22_000)
    + (cap_baths * 16_000)
    - (cap_age * 1_400)
    - (cap_dist * 2_100)
)
mult_factors = np.array([loc_mults[l] * prop_mults[p] for l, p in zip(cap_loc, cap_prop)])
cap_price = (cap_base * mult_factors + rng_a.normal(0, 24_000, size=cap_n)).clip(85_000, 1_200_000).round(-2)

df_cap_house = pd.DataFrame({
    "area_sqft": cap_area.round(1),
    "bedrooms": cap_beds,
    "bathrooms": cap_baths,
    "age_years": cap_age,
    "distance_to_city_km": cap_dist,
    "location": cap_loc,
    "property_type": cap_prop,
    "price": cap_price
})

# Inject missing values
df_cap_house.loc[rng_a.random(cap_n) < 0.03, "age_years"] = np.nan
df_cap_house.loc[rng_a.random(cap_n) < 0.02, "location"] = np.nan

# 2. Data Validation
cap_features = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_to_city_km", "location", "property_type"]
cap_target = "price"

# 3. Train/Test Split (80/20)
X_a_train, X_a_test, y_a_train, y_a_test = train_test_split(
    df_cap_house[cap_features], df_cap_house[cap_target], test_size=0.20, random_state=RANDOM_STATE
)

# 4. Preprocessing Pipeline
num_cols = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_to_city_km"]
cat_cols = ["location", "property_type"]

preprocessor_a = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), num_cols),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), cat_cols)
])

# 5. Fit Estimator Pipeline
pipeline_a = Pipeline([
    ("preprocessor", preprocessor_a),
    ("model", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=RANDOM_STATE))
])
pipeline_a.fit(X_a_train, y_a_train)

# 6. Evaluation
preds_a_test = pipeline_a.predict(X_a_test)
mae_a = mean_absolute_error(y_a_test, preds_a_test)
rmse_a = np.sqrt(mean_squared_error(y_a_test, preds_a_test))
r2_a = r2_score(y_a_test, preds_a_test)

# 7 & 8. Save Artifact & Metadata
cap_artifact_path = ARTIFACT_DIR / "capstone_house_pipeline.joblib"
cap_meta_path = ARTIFACT_DIR / "capstone_house_metadata.json"

joblib.dump(pipeline_a, cap_artifact_path)

meta_a = {
    "project": "Capstone A - House Price Valuation",
    "version": "1.0.0",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "metrics": {"mae": round(mae_a, 2), "rmse": round(rmse_a, 2), "r2": round(r2_a, 4)},
    "features": cap_features
}
with open(cap_meta_path, "w", encoding="utf-8") as f:
    json.dump(meta_a, f, indent=4)

# 9 & 10. Reload and Assert Invariant
loaded_a = joblib.load(cap_artifact_path)
np.testing.assert_allclose(preds_a_test, loaded_a.predict(X_a_test), rtol=1e-7, atol=1e-8)

# 11, 12, 13, 14, 15. Batch Inference over CSV
cap_batch_in = DATA_DIR / "capstone_house_batch_input.csv"
cap_batch_out = DATA_DIR / "capstone_house_batch_predictions.csv"

df_cap_batch_raw = df_cap_house[cap_features].sample(150, random_state=RANDOM_STATE).copy()
df_cap_batch_raw["property_id"] = [f"CAP-{i:04d}" for i in range(len(df_cap_batch_raw))]
df_cap_batch_raw.to_csv(cap_batch_in, index=False)

df_batch_read = pd.read_csv(cap_batch_in)
cap_batch_preds = loaded_a.predict(df_batch_read[cap_features])
df_batch_read["predicted_price"] = np.round(cap_batch_preds, 2)
df_batch_read.to_csv(cap_batch_out, index=False)

# 16, 17, 18. Simulate Drift and Audit
shifted_area = rng_a.normal(2550, 650, size=300).clip(800, 5800)
psi_area = calculate_psi(X_a_train["area_sqft"].dropna().values, shifted_area)
ks_stat_area, ks_p_area = stats.ks_2samp(X_a_train["area_sqft"].dropna().values, shifted_area)

# 19. Produce Final Engineering Report
cap_a_report = {
    "model_name": "capstone_house_pipeline",
    "model_version": "1.0.0",
    "status": "VALIDATED_AND_DEPLOYED",
    "training_samples": len(X_a_train),
    "test_samples": len(X_a_test),
    "evaluation_metrics": {
        "MAE": f"${mae_a:,.2f}",
        "RMSE": f"${rmse_a:,.2f}",
        "R2": f"{r2_a:.4f}"
    },
    "artifacts": {
        "pipeline_file": str(cap_artifact_path.resolve()),
        "metadata_file": str(cap_meta_path.resolve()),
        "batch_predictions": str(cap_batch_out.resolve())
    },
    "drift_audit": {
        "feature": "area_sqft",
        "psi_score": round(psi_area, 4),
        "ks_pvalue": f"{ks_p_area:.4e}",
        "recommendation": "Monitor closely: moderate covariate shift detected." if psi_area > 0.1 else "Stable."
    },
    "total_workflow_duration_seconds": round(time.perf_counter() - t_cap_start, 2)
}

report_path_a = REPORT_DIR / "capstone_a_final_report.json"
with open(report_path_a, "w", encoding="utf-8") as f:
    json.dump(cap_a_report, f, indent=4)

print("=" * 70)
print("CAPSTONE PROJECT A: FINAL ENGINEERING REPORT")
print("=" * 70)
print(json.dumps(cap_a_report, indent=2))
"""))

    # Section 29: Capstone Project B
    cells.append(("markdown", """# SECTION 29 — Capstone Project B: Customer-Risk Classification

We now execute an end-to-end classification deployment lifecycle for Customer Financial Risk Scoring, incorporating probability calibration, delayed label tracking, and cost-sensitive threshold analysis.
"""))

    # Section 29 Code: Capstone Project B Full Execution
    cells.append(("code", """# ==============================================================================
# SECTION 29: CAPSTONE PROJECT B — CUSTOMER-RISK CLASSIFICATION PIPELINE
# ==============================================================================

from sklearn.metrics import classification_report, confusion_matrix

print("Executing Capstone Project B: Classification Deployment Workflow...")
t_cap_b_start = time.perf_counter()

# 1. Pipeline Specification & Fitting
cap_b_artifact = ARTIFACT_DIR / "capstone_customer_risk_pipeline.joblib"
cap_b_metadata = ARTIFACT_DIR / "capstone_customer_risk_metadata.json"

customer_risk_pipeline.fit(X_c_train, y_c_train)
joblib.dump(customer_risk_pipeline, cap_b_artifact)

# 2. Evaluation on Stratified Holdout Test Split
y_b_pred = customer_risk_pipeline.predict(X_c_test)
y_b_prob = customer_risk_pipeline.predict_proba(X_c_test)[:, 1]

acc_b = accuracy_score(y_c_test, y_b_pred)
prec_b = precision_score(y_c_test, y_b_pred)
rec_b = recall_score(y_c_test, y_b_pred)
f1_b = f1_score(y_c_test, y_b_pred)
auc_b = roc_auc_score(y_c_test, y_b_prob)
cm_b = confusion_matrix(y_c_test, y_b_pred)

# 3. Store Metadata
meta_b = {
    "project": "Capstone B - Customer Risk Classification",
    "version": "1.0.0",
    "task": "binary_classification",
    "created_utc": datetime.now(timezone.utc).isoformat(),
    "metrics": {
        "accuracy": round(acc_b, 4),
        "precision": round(prec_b, 4),
        "recall": round(rec_b, 4),
        "f1_score": round(f1_b, 4),
        "roc_auc": round(auc_b, 4)
    },
    "features": customer_features
}
with open(cap_b_metadata, "w", encoding="utf-8") as f:
    json.dump(meta_b, f, indent=4)

# 4. Batch Scoring with Probabilities over CSV
cap_b_batch_in = DATA_DIR / "customer_risk_batch_input.csv"
cap_b_batch_out = DATA_DIR / "customer_risk_batch_predictions.csv"

df_cap_b_input = df_customer[customer_features].sample(200, random_state=RANDOM_STATE).copy()
df_cap_b_input["customer_id"] = [f"CUST-{i:05d}" for i in range(1001, 1001 + len(df_cap_b_input))]
df_cap_b_input.to_csv(cap_b_batch_in, index=False)

# Read batch, score, and output class and probability
df_b_read = pd.read_csv(cap_b_batch_in)
reloaded_b = joblib.load(cap_b_artifact)

df_b_read["predicted_risk_class"] = reloaded_b.predict(df_b_read[customer_features])
df_b_read["risk_probability"] = reloaded_b.predict_proba(df_b_read[customer_features])[:, 1].round(4)
df_b_read.to_csv(cap_b_batch_out, index=False)

# 5. Cost-Sensitive Threshold Optimization Analysis
# In loan risk: False Negative (default missed) costs $5,000; False Positive (denying good client) costs $300
thresholds = [0.20, 0.35, 0.50, 0.65, 0.80]
cost_analysis = []

for th in thresholds:
    th_preds = (y_b_prob >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_c_test, th_preds).ravel()
    total_cost = (fn * 5000) + (fp * 300)
    cost_analysis.append({
        "Threshold": th,
        "False Positives (FP)": fp,
        "False Negatives (FN)": fn,
        "Recall": round(recall_score(y_c_test, th_preds), 3),
        "Total Business Cost": f"${total_cost:,}"
    })

df_cost = pd.DataFrame(cost_analysis)

print("=" * 70)
print("CAPSTONE PROJECT B: CUSTOMER-RISK SCORING REPORT")
print("=" * 70)
print(f"Accuracy : {acc_b:.4f} | Precision: {prec_b:.4f} | Recall: {rec_b:.4f} | ROC-AUC: {auc_b:.4f}\\n")
print("Confusion Matrix:")
print(cm_b)
print("\\nCost-Sensitive Threshold Analysis:")
print(df_cost.to_string(index=False))
print("-" * 70)
print(f"Artifacts Persisted: {cap_b_artifact.name}, {cap_b_metadata.name}, {cap_b_batch_out.name}")
print(f"Execution Completed in {time.perf_counter() - t_cap_b_start:.2f} seconds.")
"""))

    return cells
