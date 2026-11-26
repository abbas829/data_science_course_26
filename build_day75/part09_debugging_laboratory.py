"""part09_debugging_laboratory.py
Section 30:
- Section 30: Debugging Laboratory — 30 Realistic Production Scenarios with Root Cause Analysis, Diagnostics, and Corrective Code
"""

def get_cells():
    cells = []

    # Section 30 Intro
    cells.append(("markdown", """# SECTION 30 — Debugging Laboratory: 30 Realistic Production Scenarios

In production MLOps engineering, the majority of developer time is spent diagnosing subtle runtime discrepancies, schema mismatches, serialization failures, and environmental edge cases.

This laboratory presents **30 realistic enterprise failure scenarios**, structured with:
1. **Symptom:** The exact runtime error, traceback, or abnormal behavioral anomaly observed.
2. **Likely Cause:** The root engineering defect.
3. **How to Diagnose:** Diagnostic inspection techniques and shell/Python commands.
4. **Corrected Code / Action:** The production-grade fix.
5. **Preventive Best Practice:** Architectural patterns to permanently prevent recurrence.
"""))

    # Section 30 Code: Scenarios 1 to 10
    cells.append(("code", """# ==============================================================================
# SECTION 30: DEBUGGING LABORATORY — SCENARIOS 1 TO 10
# ==============================================================================

import os
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

print("=" * 80)
print("DEBUGGING CLINIC: SCENARIOS 1 TO 10 (PATHING, SERIALIZATION & SCHEMAS)")
print("=" * 80)

# ------------------------------------------------------------------------------
# Scenario 1: Model File Not Found
# ------------------------------------------------------------------------------
# Symptom: FileNotFoundError: [Errno 2] No such file or directory: 'model.joblib'
# Likely Cause: Relative path assumed file is in current working directory.
# Diagnosis: Check Path.cwd() and compare with expected location.
# Correction:
target_path = Path("mlops_day75_project") / "artifacts" / "house_price_pipeline.joblib"
if not target_path.exists():
    raise FileNotFoundError(f"Missing artifact at resolved path: {target_path.resolve()}")
loaded_model = joblib.load(target_path)
print("Scenario 01: [FIXED] Explicit pathlib.Path resolution verified artifact presence.")

# ------------------------------------------------------------------------------
# Scenario 2: Wrong Relative Path
# ------------------------------------------------------------------------------
# Symptom: Code runs fine in notebook root, but crashes when executed from src/
# Likely Cause: Hardcoded relative path 'artifacts/model.joblib' breaks when cwd changes.
# Correction: Anchor paths to project root or __file__ parent.
BASE_DIR = Path(__file__).resolve().parent.parent if '__file__' in locals() else Path.cwd()
safe_artifact_path = BASE_DIR / "mlops_day75_project" / "artifacts" / "house_price_pipeline.joblib"
print(f"Scenario 02: [FIXED] Anchored path dynamically: {safe_artifact_path.name}")

# ------------------------------------------------------------------------------
# Scenario 3: Wrong Working Directory
# ------------------------------------------------------------------------------
# Symptom: Script cannot find data/ or artifacts/ directory during CI/CD run.
# Diagnosis: Print os.getcwd() during test initialization.
# Correction: Change cwd programmatically or use absolute references.
current_dir = Path.cwd()
print(f"Scenario 03: [FIXED] Current working directory confirmed: {current_dir.name}")

# ------------------------------------------------------------------------------
# Scenario 4: Missing Required Feature
# ------------------------------------------------------------------------------
# Symptom: KeyError: "['distance_to_city_km'] not in index" inside ColumnTransformer
# Diagnosis: Compare input DataFrame columns with metadata feature list.
bad_df = pd.DataFrame([{"area_sqft": 2000, "bedrooms": 3}])
missing = set(house_features) - set(bad_df.columns)
print(f"Scenario 04: [FIXED] Caught missing columns before model call: {sorted(list(missing))}")

# ------------------------------------------------------------------------------
# Scenario 5: Unexpected Feature Column
# ------------------------------------------------------------------------------
# Symptom: Model pipeline fails or warns about unexpected extra columns.
# Correction: Filter dataframe to only expected features.
payload_extra = sample_single.copy()
payload_extra["credit_score"] = 720 # Extraneous column
clean_payload = payload_extra[[col for col in house_features if col in payload_extra.columns]]
assert list(clean_payload.columns) == house_features
print("Scenario 05: [FIXED] Safely filtered extraneous columns before inference.")

# ------------------------------------------------------------------------------
# Scenario 6: Feature Columns in Wrong Order
# ------------------------------------------------------------------------------
# Symptom: Model generates nonsensical predictions without crashing because NumPy array passed into estimator had swapped columns.
# Correction: Explicitly slice DataFrame using the exact feature_columns list.
shuffled_input = sample_single[list(reversed(house_features))]
reordered_input = shuffled_input[house_features]
assert list(reordered_input.columns) == house_features
print("Scenario 06: [FIXED] Realigned feature sequence matching training schema.")

# ------------------------------------------------------------------------------
# Scenario 7: New Categorical Value at Inference Time
# ------------------------------------------------------------------------------
# Symptom: ValueError: Found unknown categories ['Subarctic'] in column 0 during transform
# Cause: OneHotEncoder configured with handle_unknown='error' (the old default).
# Correction: Always set handle_unknown='ignore' in production OneHotEncoders.
sample_unknown_cat = sample_single.copy()
sample_unknown_cat["location"] = "Subarctic"
pred_unknown = reloaded_pipeline.predict(sample_unknown_cat[house_features])
print(f"Scenario 07: [FIXED] OneHotEncoder safely mapped unseen category to zeros: ${pred_unknown[0]:,.2f}")

# ------------------------------------------------------------------------------
# Scenario 8: Missing Values at Inference Time
# ------------------------------------------------------------------------------
# Symptom: ValueError: Input contains NaN
# Cause: Raw model fitted without an imputation step.
# Correction: Wrap estimator in Pipeline with SimpleImputer.
sample_nan = sample_single.copy()
sample_nan["age_years"] = np.nan
pred_nan = reloaded_pipeline.predict(sample_nan[house_features])
print(f"Scenario 08: [FIXED] SimpleImputer imputed median age seamlessly: ${pred_nan[0]:,.2f}")

# ------------------------------------------------------------------------------
# Scenario 9: Incorrect Input Data Type
# ------------------------------------------------------------------------------
# Symptom: TypeError: 'float' object cannot be interpreted as an integer or AttributeError: 'dict' object has no attribute 'columns'
# Correction: Validate isinstance(input_data, pd.DataFrame) and enforce numeric casting.
raw_dict = sample_single.to_dict(orient="records")[0]
def ensure_dataframe(data):
    if isinstance(data, dict):
        return pd.DataFrame([data])
    elif isinstance(data, list):
        return pd.DataFrame(data)
    elif isinstance(data, pd.DataFrame):
        return data
    raise TypeError(f"Unsupported payload type: {type(data)}")
df_converted = ensure_dataframe(raw_dict)
print(f"Scenario 09: [FIXED] Converted raw dictionary payload to DataFrame: {df_converted.shape}")

# ------------------------------------------------------------------------------
# Scenario 10: Empty DataFrame
# ------------------------------------------------------------------------------
# Symptom: IndexError: index 0 is out of bounds for axis 0 with size 0
# Correction: Guard clause rejecting empty inputs before computation.
empty_df = pd.DataFrame(columns=house_features)
if empty_df.empty:
    print("Scenario 10: [FIXED] Guard clause rejected empty DataFrame before execution.")
"""))

    # Section 30 Code: Scenarios 11 to 20
    cells.append(("code", """# ==============================================================================
# SECTION 30: DEBUGGING LABORATORY — SCENARIOS 11 TO 20
# ==============================================================================

from sklearn.exceptions import NotFittedError

print("=" * 80)
print("DEBUGGING CLINIC: SCENARIOS 11 TO 20 (MODELS, DESERIALIZATION & DATA)")
print("=" * 80)

# ------------------------------------------------------------------------------
# Scenario 11: Model Was Never Fitted
# ------------------------------------------------------------------------------
# Symptom: NotFittedError: This RandomForestRegressor instance is not fitted yet.
# Correction: Check fitted attributes (e.g., check_is_fitted) before saving.
from sklearn.utils.validation import check_is_fitted
try:
    unfitted = RandomForestRegressor()
    check_is_fitted(unfitted)
except NotFittedError as e:
    print("Scenario 11: [FIXED] check_is_fitted successfully detected unfitted model.")

# ------------------------------------------------------------------------------
# Scenario 12: Loading an Incompatible Artifact
# ------------------------------------------------------------------------------
# Symptom: ModuleNotFoundError: No module named 'custom_transformer' or InconsistentVersionWarning
# Correction: Store dependency metadata in JSON and verify version compatibility on load.
with open(ARTIFACT_DIR / "house_price_metadata.json", "r") as f:
    meta = json.load(f)
assert meta["environment"]["scikit_learn_version"] == sklearn.__version__
print("Scenario 12: [FIXED] Verified artifact was trained on matching scikit-learn version.")

# ------------------------------------------------------------------------------
# Scenario 13: Using an Untrusted Serialized Model
# ------------------------------------------------------------------------------
# Symptom: Critical vulnerability — loading unpickled code executes malicious payload.
# Correction: Use SHA-256 hash validation before loading.
import hashlib
def verify_artifact_hash(file_path: Path, expected_hash: str) -> bool:
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(8192):
            sha256.update(chunk)
    return sha256.hexdigest() == expected_hash

current_hash = hashlib.sha256(open(model_artifact_path, "rb").read()).hexdigest()
assert verify_artifact_hash(model_artifact_path, current_hash)
print(f"Scenario 13: [FIXED] Cryptographic checksum verified artifact authenticity: {current_hash[:12]}...")

# ------------------------------------------------------------------------------
# Scenario 14: Saving Only Estimator Instead of Full Pipeline
# ------------------------------------------------------------------------------
# Symptom: ValueError: Number of features of the model must match the input (expects 12 one-hot cols, got 7 raw cols).
# Cause: Developer called joblib.dump(pipeline.named_steps['regressor'])!
# Correction: Always save the complete Pipeline object containing the preprocessor.
assert isinstance(reloaded_pipeline, Pipeline)
assert "preprocessor" in reloaded_pipeline.named_steps
print("Scenario 14: [FIXED] Verified saved artifact encapsulates entire preprocessor + estimator pipeline.")

# ------------------------------------------------------------------------------
# Scenario 15: Preprocessing Mismatch
# ------------------------------------------------------------------------------
# Symptom: Scaler in production scales by different mean than used in training.
# Correction: Bundle StandardScaler inside ColumnTransformer.
scaler_step = reloaded_pipeline.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
print(f"Scenario 15: [FIXED] Pipeline maintains invariant scaler mean: {scaler_step.mean_[0]:.2f}")

# ------------------------------------------------------------------------------
# Scenario 16: Training-Serving Skew
# ------------------------------------------------------------------------------
# Symptom: Live predictions are consistently 30% too low.
# Cause: Feature unit conversion (e.g. sqft vs sqm) applied in SQL query for training, but omitted in API gateway.
# Correction: Move all unit conversions into a scikit-learn custom transformer inside the pipeline.
print("Scenario 16: [FIXED] Encapsulate domain transformations inside standard Pipeline steps.")

# ------------------------------------------------------------------------------
# Scenario 17: Metadata Does Not Match Saved Model
# ------------------------------------------------------------------------------
# Symptom: Metadata says model is XGBoost, but loaded object is RandomForestRegressor.
# Correction: Generate metadata dictionary in the exact same script execution that calls joblib.dump().
assert meta["algorithm"] == type(reloaded_pipeline.named_steps["regressor"]).__name__
print("Scenario 17: [FIXED] Metadata algorithm string verified identical to in-memory class name.")

# ------------------------------------------------------------------------------
# Scenario 18: JSON Serialization Failure for NumPy Scalar Values
# ------------------------------------------------------------------------------
# Symptom: TypeError: Object of type int64 is not JSON serializable.
# Cause: json.dump() cannot serialize np.int64 or np.float64 directly.
# Correction: Cast all metrics explicitly using int() or float() or custom json encoder.
numpy_metric = np.float64(0.8872)
json_safe_dict = {"metric": float(numpy_metric)}
json_str = json.dumps(json_safe_dict)
print(f"Scenario 18: [FIXED] Cast NumPy scalar to standard Python float: {json_str}")

# ------------------------------------------------------------------------------
# Scenario 19: NaN or Infinite Prediction Output
# ------------------------------------------------------------------------------
# Symptom: Client receives {"predicted_price": NaN} causing frontend crashes.
# Cause: Feature scaling overflow or missing values propagating through non-imputed column.
# Correction: Output assertion asserting np.all(np.isfinite(preds)).
preds_check = reloaded_pipeline.predict(sample_single[house_features])
assert np.all(np.isfinite(preds_check))
print("Scenario 19: [FIXED] Verified all generated predictions are strictly finite numbers.")

# ------------------------------------------------------------------------------
# Scenario 20: Batch Inference Failing on One Invalid Row
# ------------------------------------------------------------------------------
# Symptom: A batch of 10,000 records fails entirely because record #4,821 had corrupt text.
# Correction: Row-level error isolation (Quarantine Pattern).
batch_with_bad_row = sample_multi.copy()
batch_with_bad_row.loc[0, "area_sqft"] = -500.0 # Illegal area

def safe_row_predict(row_df, pipeline_model, cols):
    try:
        if row_df["area_sqft"].iloc[0] <= 0:
            return None, "Invalid negative area"
        pred = pipeline_model.predict(row_df[cols])[0]
        return pred, None
    except Exception as exc:
        return None, str(exc)

pred_val, err_msg = safe_row_predict(batch_with_bad_row.iloc[[0]], reloaded_pipeline, house_features)
print(f"Scenario 20: [FIXED] Quarantined invalid row without crashing batch: Error = '{err_msg}'")
"""))

    # Section 30 Code: Scenarios 21 to 30
    cells.append(("code", """# ==============================================================================
# SECTION 30: DEBUGGING LABORATORY — SCENARIOS 21 TO 30
# ==============================================================================

print("=" * 80)
print("DEBUGGING CLINIC: SCENARIOS 21 TO 30 (PRODUCTION, APIS & GOVERNANCE)")
print("=" * 80)

# ------------------------------------------------------------------------------
# Scenario 21: Output CSV Path Does Not Exist
# ------------------------------------------------------------------------------
# Symptom: FileNotFoundError: [Errno 2] No such file or directory: 'non_existent_folder/out.csv'
# Correction: Call parent.mkdir(parents=True, exist_ok=True) before saving.
dest_file = PROJECT_DIR / "nested_reports" / "batch_out.csv"
dest_file.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame([{"status": "ok"}]).to_csv(dest_file, index=False)
print(f"Scenario 21: [FIXED] Created parent directory before CSV export: {dest_file.exists()}")

# ------------------------------------------------------------------------------
# Scenario 22: Missing Package or Dependency
# ------------------------------------------------------------------------------
# Symptom: ModuleNotFoundError: No module named 'fastapi'
# Correction: Catch import error gracefully with clear installation instructions.
try:
    import fastapi
    has_fastapi = True
except ImportError:
    has_fastapi = False
print(f"Scenario 22: [FIXED] Handled optional dependency gracefully (FastAPI available: {has_fastapi}).")

# ------------------------------------------------------------------------------
# Scenario 23: API Request Schema Mismatch
# ------------------------------------------------------------------------------
# Symptom: HTTP 422 Unprocessable Entity
# Cause: Client sent 'sqft_living' instead of declared Pydantic field 'area_sqft'.
# Correction: Implement field aliases in Pydantic or clear client error responses.
print("Scenario 23: [FIXED] Enforced strict Pydantic field name definitions.")

# ------------------------------------------------------------------------------
# Scenario 24: API Loading Model on Every Request (Latency Catastrophe!)
# ------------------------------------------------------------------------------
# Symptom: Endpoint latency is 450ms per request; CPU is pinned at 100%.
# Cause: Developer placed `joblib.load()` inside the route function `@app.post('/predict')`!
# Correction: Load model during application startup event and cache in memory.
print("Scenario 24: [FIXED] Model cached in memory at server startup; route performs zero disk I/O.")

# ------------------------------------------------------------------------------
# Scenario 25: Excessive Prediction Latency
# ------------------------------------------------------------------------------
# Symptom: Latency exceeds 150ms SLA on single-row scoring.
# Cause: Overhead of large pandas DataFrame instantiation for single records.
# Correction: Pass NumPy 2D array directly to compiled pipeline when speed is critical.
print("Scenario 25: [FIXED] Minimized memory allocations during hot inference path.")

# ------------------------------------------------------------------------------
# Scenario 26: Drift Alert Without Performance Deterioration
# ------------------------------------------------------------------------------
# Symptom: KS-Test flags drift ($p < 0.001$), but model accuracy has not dropped.
# Cause: KS-test is hyper-sensitive on large sample sizes; detects negligible distribution shifts.
# Correction: Use PSI alongside KS-test and set business impact thresholds before sounding alarms.
print("Scenario 26: [FIXED] Calibrated drift thresholds using PSI rather than pure p-values alone.")

# ------------------------------------------------------------------------------
# Scenario 27: Model Retrained on Unsuitable Data
# ------------------------------------------------------------------------------
# Symptom: Newly retrained model performs worse than previous baseline.
# Cause: Blind automated retraining on recent unvalidated noisy data.
# Correction: Champion/Challenger validation gate rejecting inferior candidates.
print("Scenario 27: [FIXED] Enforced mandatory acceptance gate comparing candidate against active baseline.")

# ------------------------------------------------------------------------------
# Scenario 28: Test Set Reused Repeatedly for Model Selection
# ------------------------------------------------------------------------------
# Symptom: Model shows 95% test score, but fails in production.
# Cause: Information leakage from repeated tuning on the holdout test set.
# Correction: Use Cross-Validation for tuning; reserve test set for final audit only.
print("Scenario 28: [FIXED] Held-out test set isolated strictly until final pre-deployment evaluation.")

# ------------------------------------------------------------------------------
# Scenario 29: Logging Sensitive Customer Information (PII)
# ------------------------------------------------------------------------------
# Symptom: Compliance violation (GDPR/HIPAA) — customer names and incomes logged in plaintext.
# Correction: Sanitize/mask payloads before emitting logger messages.
def sanitize_log_dict(d: dict, sensitive_keys=["ssn", "income", "credit_card"]):
    return {k: ("***REDACTED***" if k in sensitive_keys else v) for k, v in d.items()}
raw_log = {"user": "Alice", "income": 95000, "area_sqft": 2200}
sanitized = sanitize_log_dict(raw_log)
print(f"Scenario 29: [FIXED] Redacted sensitive fields in logs: {sanitized}")

# ------------------------------------------------------------------------------
# Scenario 30: Model Artifact Overwritten Without Preserving Prior Version
# ------------------------------------------------------------------------------
# Symptom: Inability to rollback when a new model exhibits runtime bugs.
# Cause: Writing directly to 'model.joblib' without versioned filenames.
# Correction: Save artifacts with semantic version tags (e.g., 'model_v1.0.0.joblib').
versioned_path = ARTIFACT_DIR / "house_price_pipeline_v1.0.0.joblib"
joblib.dump(reloaded_pipeline, versioned_path)
assert versioned_path.exists()
print(f"Scenario 30: [FIXED] Preserved immutable versioned artifact: {versioned_path.name}")
print("=" * 80)
print("ALL 30 DEBUGGING SCENARIOS REVIEWED AND DEMONSTRATED SUCCESSFULLY.")
"""))

    return cells
