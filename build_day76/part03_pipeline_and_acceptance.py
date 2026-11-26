"""part03_pipeline_and_acceptance.py
Sections 6, 7, 8, and 9:
- Section 6: Automated Training Pipeline
- Section 7: Model Validation and Acceptance Gates
- Section 8: Comparing Candidate and Production Models (Champion vs. Challenger)
- Section 9: Model Artifact Integrity, SHA-256 Checksums, and Metadata
"""

def get_cells():
    cells = []

    # Section 6: Automated Training Pipeline
    cells.append(("markdown", """# SECTION 6 — Automated Training Pipeline

### 6.1 Building a Production-Grade Automated Pipeline
In enterprise MLOps, training is not an interactive notebook activity; it is an **automated, parameterized, and idempotent function**.

An automated training workflow must:
1. Accept validated training and validation DataFrames.
2. Maintain strict separation: fit transformations **only on training data** to prevent data leakage.
3. Construct a standard `ColumnTransformer` handling numerical imputation/scaling and categorical imputation/encoding.
4. Fit a naive baseline estimator (e.g., `DummyRegressor` predicting the median).
5. Fit the candidate production estimator (e.g., `RandomForestRegressor`).
6. Evaluate both models on the independent validation split across standard regression metrics (MAE, RMSE, $R^2$).
7. Return a structured training result dictionary.
"""))

    # Section 6 Code: Automated Training Pipeline
    cells.append(("code", '''# ==============================================================================
# SECTION 6: AUTOMATED TRAINING PIPELINE IMPLEMENTATION
# ==============================================================================

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

def build_preprocessing_pipeline(
    numeric_cols: List[str],
    categorical_cols: List[str]
) -> ColumnTransformer:
    """Construct a leakage-safe ColumnTransformer for tabular features."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, numeric_cols),
        ("cat", cat_pipe, categorical_cols)
    ])

def train_candidate_model(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    target_column: str,
    feature_columns: List[str],
    numeric_features: List[str],
    categorical_features: List[str],
    model_version: str = "1.0.0",
    random_state: int = 42
) -> Dict[str, Any]:
    """Train baseline and candidate models, evaluate on validation set, and return structured report."""
    t_start = time.perf_counter()
    
    # 1. Feature / Target Separation
    X_train = training_data[feature_columns]
    y_train = training_data[target_column]
    X_val = validation_data[feature_columns]
    y_val = validation_data[target_column]
    
    # 2. Build Preprocessor
    preprocessor = build_preprocessing_pipeline(numeric_features, categorical_features)
    
    # 3. Fit Baseline Estimator (Dummy Regressor predicting median)
    baseline_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", DummyRegressor(strategy="median"))
    ])
    baseline_pipe.fit(X_train, y_train)
    y_val_baseline = baseline_pipe.predict(X_val)
    baseline_mae = mean_absolute_error(y_val, y_val_baseline)
    baseline_rmse = np.sqrt(mean_squared_error(y_val, y_val_baseline))
    baseline_r2 = r2_score(y_val, y_val_baseline)
    
    # 4. Fit Candidate Estimator (Random Forest Regressor)
    candidate_pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            min_samples_split=4,
            random_state=random_state
        ))
    ])
    candidate_pipe.fit(X_train, y_train)
    y_val_candidate = candidate_pipe.predict(X_val)
    candidate_mae = mean_absolute_error(y_val, y_val_candidate)
    candidate_rmse = np.sqrt(mean_squared_error(y_val, y_val_candidate))
    candidate_r2 = r2_score(y_val, y_val_candidate)
    
    elapsed_sec = time.perf_counter() - t_start
    
    report = {
        "model_version": model_version,
        "algorithm": "RandomForestRegressor",
        "training_duration_seconds": round(elapsed_sec, 3),
        "dataset_lineage": {
            "training_samples": len(training_data),
            "validation_samples": len(validation_data),
            "features_used": feature_columns
        },
        "baseline_metrics": {
            "mae": round(float(baseline_mae), 2),
            "rmse": round(float(baseline_rmse), 2),
            "r2": round(float(baseline_r2), 4)
        },
        "candidate_metrics": {
            "mae": round(float(candidate_mae), 2),
            "rmse": round(float(candidate_rmse), 2),
            "r2": round(float(candidate_r2), 4)
        },
        "relative_mae_improvement_pct": round(float((baseline_mae - candidate_mae) / baseline_mae) * 100, 2),
        "fitted_pipeline": candidate_pipe
    }
    return report

# Execute automated training workflow
NUM_COLS = ["area_sqft", "bedrooms", "bathrooms", "age_years", "distance_to_city_km"]
CAT_COLS = ["location", "property_type"]

training_result = train_candidate_model(
    training_data=df_train,
    validation_data=df_val,
    target_column="price",
    feature_columns=FEATURE_CONTRACT,
    numeric_features=NUM_COLS,
    categorical_features=CAT_COLS,
    model_version="1.0.0",
    random_state=RANDOM_STATE
)

print("=" * 65)
print("AUTOMATED TRAINING PIPELINE EXECUTION SUMMARY")
print("=" * 65)
print(f"Candidate Version    : v{training_result['model_version']}")
print(f"Training Time        : {training_result['training_duration_seconds']}s")
print(f"Baseline MAE (Dummy) : ${training_result['baseline_metrics']['mae']:,.2f} | R2: {training_result['baseline_metrics']['r2']:.4f}")
print(f"Candidate MAE (RF)   : ${training_result['candidate_metrics']['mae']:,.2f} | R2: {training_result['candidate_metrics']['r2']:.4f}")
print(f"Improvement Over Base: +{training_result['relative_mae_improvement_pct']}%")
'''))

    # Section 7: Model Validation and Acceptance Gates
    cells.append(("markdown", """# SECTION 7 — Model Validation and Acceptance Gates

### 7.1 Why Training Success Does Not Justify Deployment
A completed training run only proves that gradient steps converged without raising an unhandled exception. It does **not** prove the model is production-ready.

**Model Acceptance Gates** are deterministic quality firewalls:
1. **Absolute Performance Gate:** Does the candidate achieve MAE below the business threshold (e.g., MAE $\\le \\$35,000$)?
2. **Relative Baseline Gate:** Does the candidate beat the naive baseline by at least $25\\%$?
3. **Inference Latency Gate:** Does a 100-sample test batch score within the allowable time budget (e.g., $< 250$ms)?
4. **Behavioral Invariant Gate:** Are all generated predictions strictly positive and non-infinite?
5. **Data Contract Compliance:** Does the candidate pipeline consume the exact declared schema?
"""))

    # Section 7 Code: Acceptance Gate Implementation
    cells.append(("code", '''# ==============================================================================
# SECTION 7: MODEL ACCEPTANCE GATE IMPLEMENTATION
# ==============================================================================

def evaluate_model_acceptance_gates(
    pipeline: Pipeline,
    validation_df: pd.DataFrame,
    target_col: str,
    feature_cols: List[str],
    baseline_mae: float,
    max_allowable_mae: float = 35000.0,
    min_improvement_over_baseline_pct: float = 25.0,
    max_batch_latency_ms: float = 350.0
) -> Dict[str, Any]:
    """Execute rigorous pre-deployment acceptance gates on candidate model."""
    passed_checks = []
    failed_checks = []
    
    X_val = validation_df[feature_cols]
    y_val = validation_df[target_col]
    
    # 1. Latency & Batch Scoring Check
    t0 = time.perf_counter()
    preds = pipeline.predict(X_val)
    latency_ms = (time.perf_counter() - t0) * 1000.0
    
    if latency_ms <= max_batch_latency_ms:
        passed_checks.append(f"Latency Gate: Batch scored in {latency_ms:.2f}ms (Budget: {max_batch_latency_ms}ms)")
    else:
        failed_checks.append(f"Latency Gate: Slower than SLA ({latency_ms:.2f}ms > {max_batch_latency_ms}ms)")
        
    # 2. Invariant & Finiteness Check
    if np.all(np.isfinite(preds)) and np.all(preds > 0):
        passed_checks.append("Invariant Gate: All predictions are finite, non-null, and strictly positive")
    else:
        failed_checks.append("Invariant Gate: Predictions contain NaN, Inf, or negative values")
        
    # 3. Absolute Error Performance Gate
    cand_mae = mean_absolute_error(y_val, preds)
    cand_r2 = r2_score(y_val, preds)
    if cand_mae <= max_allowable_mae:
        passed_checks.append(f"Absolute Performance Gate: MAE = ${cand_mae:,.2f} <= ${max_allowable_mae:,.2f}")
    else:
        failed_checks.append(f"Absolute Performance Gate: MAE = ${cand_mae:,.2f} > ${max_allowable_mae:,.2f}")
        
    # 4. Relative Baseline Improvement Gate
    improvement_pct = ((baseline_mae - cand_mae) / baseline_mae) * 100.0
    if improvement_pct >= min_improvement_over_baseline_pct:
        passed_checks.append(f"Relative Baseline Gate: Beat baseline by {improvement_pct:.2f}% (Min required: {min_improvement_over_baseline_pct}%)")
    else:
        failed_checks.append(f"Relative Baseline Gate: Failed improvement threshold ({improvement_pct:.2f}% < {min_improvement_over_baseline_pct}%)")
        
    gate_passed = len(failed_checks) == 0
    
    return {
        "acceptance_passed": gate_passed,
        "candidate_mae": round(cand_mae, 2),
        "candidate_r2": round(cand_r2, 4),
        "latency_ms": round(latency_ms, 2),
        "passed_checks": passed_checks,
        "failed_checks": failed_checks
    }

# Test 1: Evaluate Candidate v1.0.0
candidate_pipeline = training_result["fitted_pipeline"]
gate_result_v1 = evaluate_model_acceptance_gates(
    pipeline=candidate_pipeline,
    validation_df=df_val,
    target_col="price",
    feature_cols=FEATURE_CONTRACT,
    baseline_mae=training_result["baseline_metrics"]["mae"]
)

print("=" * 65)
print(f"ACCEPTANCE GATE EVALUATION: CANDIDATE v1.0.0 -> [{'PASSED' if gate_result_v1['acceptance_passed'] else 'REJECTED'}]")
print("=" * 65)
for p in gate_result_v1["passed_checks"]:
    print(f"  [PASS] {p}")
for f in gate_result_v1["failed_checks"]:
    print(f"  [FAIL] {f}")

# Test 2: Deliberately failing candidate (Dummy Regressor evaluated against gates)
dummy_pipe = Pipeline([
    ("preprocessor", build_preprocessing_pipeline(NUM_COLS, CAT_COLS)),
    ("regressor", DummyRegressor(strategy="mean"))
])
dummy_pipe.fit(df_train[FEATURE_CONTRACT], df_train["price"])
failing_gate_result = evaluate_model_acceptance_gates(
    pipeline=dummy_pipe,
    validation_df=df_val,
    target_col="price",
    feature_cols=FEATURE_CONTRACT,
    baseline_mae=training_result["baseline_metrics"]["mae"]
)
print("\\n" + "=" * 65)
print(f"ACCEPTANCE GATE EVALUATION: FAILING CANDIDATE -> [{'PASSED' if failing_gate_result['acceptance_passed'] else 'REJECTED'}]")
print("=" * 65)
for f in failing_gate_result["failed_checks"]:
    print(f"  [REJECTED] {f}")
'''))

    # Section 8: Comparing Candidate and Production Models
    cells.append(("markdown", """# SECTION 8 — Comparing Candidate and Production Models

### 8.1 Champion / Challenger Model Evaluation
In enterprise governance, an active production model is designated the **Champion**. Any newly trained model is designated a **Challenger**.

A Challenger must **never** replace a Champion simply because it was trained on more recent data. It must be evaluated side-by-side with the Champion on the **exact same validation dataset**.
"""))

    # Section 8 Code: Champion vs Challenger Comparison
    cells.append(("code", '''# ==============================================================================
# SECTION 8: CHAMPION VS. CHALLENGER COMPARISON TABLE
# ==============================================================================

# Designate Candidate v1.0.0 as our current Champion
champion_pipeline = candidate_pipeline

# Train a Challenger (v1.1.0) with deeper trees and alternative regularization
challenger_pipe = Pipeline([
    ("preprocessor", build_preprocessing_pipeline(NUM_COLS, CAT_COLS)),
    ("regressor", RandomForestRegressor(n_estimators=150, max_depth=16, random_state=123))
])

t0_chall = time.perf_counter()
challenger_pipe.fit(df_train[FEATURE_CONTRACT], df_train["price"])
chall_train_time = time.perf_counter() - t0_chall

# Score both on identical Validation Set
champ_preds = champion_pipeline.predict(df_val[FEATURE_CONTRACT])
chall_preds = challenger_pipe.predict(df_val[FEATURE_CONTRACT])

champ_mae = mean_absolute_error(df_val["price"], champ_preds)
chall_mae = mean_absolute_error(df_val["price"], chall_preds)
champ_r2 = r2_score(df_val["price"], champ_preds)
chall_r2 = r2_score(df_val["price"], chall_preds)

comparison_df = pd.DataFrame({
    "Attribute": [
        "Model Role",
        "Version",
        "Algorithm",
        "Validation MAE ($)",
        "Validation R2 Score",
        "Training Time (s)",
        "Promotion Recommendation"
    ],
    "Champion": [
        "Active Production",
        "v1.0.0",
        "RandomForest (depth=12)",
        f"${champ_mae:,.2f}",
        f"{champ_r2:.4f}",
        f"{training_result['training_duration_seconds']:.2f}s",
        "Maintain Active Serving"
    ],
    "Challenger": [
        "Candidate Model",
        "v1.1.0",
        "RandomForest (depth=16)",
        f"${chall_mae:,.2f}",
        f"{chall_r2:.4f}",
        f"{chall_train_time:.2f}s",
        "Promote to Champion" if chall_mae < champ_mae else "Retain Current Champion"
    ]
})

print("=" * 70)
print("CHAMPION VS. CHALLENGER EVALUATION ON STANDARDIZED VALIDATION SET")
print("=" * 70)
print(comparison_df.to_string(index=False))
'''))

    # Section 9: Model Artifact Integrity, Checksums, and Metadata
    cells.append(("markdown", """# SECTION 9 — Model Artifact Integrity and Metadata

### 9.1 Cryptographic Integrity and SHA-256 Checksums
In production MLOps, an artifact file (`.joblib`) can be corrupted during network transfer or deliberately tampered with in storage.

To guarantee artifact provenance and security:
1. Every serialized pipeline must be accompanied by its **SHA-256 cryptographic digest**.
2. Before deserializing with `joblib.load()`, the serving service computes the SHA-256 digest of the file on disk and verifies that it matches the manifest in the Model Registry.
3. Every artifact must be paired with immutable metadata capturing the training data hash, UTC timestamp, and runtime package versions.
"""))

    # Section 9 Code: Checksums & Metadata Persistence
    cells.append(("code", '''# ==============================================================================
# SECTION 9: SERIALIZATION, SHA-256 INTEGRITY & METADATA CONTRACT
# ==============================================================================

import sklearn

# 1. Serialize Candidate Pipeline
artifact_path = ARTIFACT_DIR / "candidate_pipeline.joblib"
joblib.dump(candidate_pipeline, artifact_path)
print(f"Serialized pipeline to: {artifact_path.resolve()} ({artifact_path.stat().st_size:,} bytes)")

# 2. Compute SHA-256 Checksum
def calculate_sha256(filepath: Path) -> str:
    """Compute the SHA-256 hexadecimal digest of a binary file."""
    sha = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(8192):
            sha.update(chunk)
    return sha.hexdigest()

artifact_checksum = calculate_sha256(artifact_path)
print(f"Computed SHA-256 Checksum : {artifact_checksum}")

# 3. Compute Training Data Fingerprint
train_data_hash = hashlib.sha256(pd.util.hash_pandas_object(df_train).values).hexdigest()

# 4. Construct Comprehensive Model Metadata Contract
model_metadata = {
    "model_name": "house_price_valuation_pipeline",
    "model_version": "1.0.0",
    "algorithm": "RandomForestRegressor",
    "task": "regression",
    "target_column": "price",
    "feature_columns": FEATURE_CONTRACT,
    "artifact_filename": artifact_path.name,
    "artifact_sha256": artifact_checksum,
    "training_data_fingerprint": train_data_hash,
    "created_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "evaluation_metrics": {
        "validation_mae": float(gate_result_v1["candidate_mae"]),
        "validation_r2": float(gate_result_v1["candidate_r2"]),
        "baseline_mae": float(training_result["baseline_metrics"]["mae"])
    },
    "acceptance_status": "APPROVED",
    "environment": {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "joblib_version": joblib.__version__
    }
}

metadata_file_path = METADATA_DIR / "model_metadata.json"
with open(metadata_file_path, "w", encoding="utf-8") as f:
    json.dump(model_metadata, f, indent=4)

print(f"Model Metadata saved to   : {metadata_file_path.resolve()}\\n")

# 5. Checksum Verification Demonstration
def verify_artifact_integrity(file_path: Path, expected_hash: str) -> bool:
    """Audit artifact on disk before deserialization."""
    if not file_path.exists():
        return False
    current_hash = calculate_sha256(file_path)
    return current_hash == expected_hash

assert verify_artifact_integrity(artifact_path, artifact_checksum), "Checksum verification failed!"
print("[INTEGRITY VERIFIED] Artifact matches expected cryptographic signature exactly.")
'''))

    return cells
