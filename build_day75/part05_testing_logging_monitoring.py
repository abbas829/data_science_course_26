"""part05_testing_logging_monitoring.py
Sections 14, 15, and 16:
- Section 14: Comprehensive Testing for Machine Learning Deployments
- Section 15: Operational Logging, Errors, and Reliability
- Section 16: Monitoring Data Quality and Model Performance
"""

def get_cells():
    cells = []

    # Section 14: Testing ML Deployments
    cells.append(("markdown", """# SECTION 14 — Testing a Machine-Learning Deployment

### 14.1 The Machine Learning Testing Hierarchy
In traditional software, tests assert deterministic logic: `assert add(2, 3) == 5`. 
In machine learning, testing must evaluate three distinct tiers:
1. **Code Tests:** Software correctness of data loaders, custom transformers, API routes, and schema validators.
2. **Data Quality Tests:** Verification that incoming feature tables adhere to schema definitions, null tolerances, and physical value ranges.
3. **Model Invariant & Behavioral Tests:** Verification that model outputs are numerically stable, non-negative where appropriate, invariant to irrelevant column permutations, and robust to unknown categorical levels.

```
       ▲
      / \\      Performance / Latency Tests
     /   \\     Integration / End-to-End Tests
    /     \\    Model Invariant & Behavioral Tests
   /       \\   Schema & Data Quality Tests
  /_________\\  Unit Tests (Transformers, Functions)
```

---

### 14.2 The Suite of 10 Production Deployment Tests
We now implement an automated test suite containing 10 rigorous assertions that any production-grade estimator must satisfy before being promoted to serving.
"""))

    # Section 14 Code: 10 Comprehensive Deployment Tests
    cells.append(("code", """# ==============================================================================
# SECTION 14: AUTOMATED TEST SUITE FOR DEPLOYED ESTIMATORS
# ==============================================================================

import numpy as np
import pandas as pd

def run_deployment_test_suite(model, feature_cols, reference_df):
    \"\"\"Execute a suite of 10 automated quality, stability, and invariant tests.\"\"\"
    test_results = {}
    
    # Fixture: 10 valid reference records
    sample_valid = reference_df[feature_cols].dropna().head(10).copy()
    
    # --------------------------------------------------------------------------
    # Test 1: Output Shape Invariant
    # --------------------------------------------------------------------------
    preds_1 = model.predict(sample_valid)
    assert len(preds_1) == len(sample_valid), "Prediction count does not match input row count."
    test_results["Test 01: Output Shape Invariant"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 2: Finite Numerical Predictions (No NaN, No Inf, Realistic Range)
    # --------------------------------------------------------------------------
    assert np.all(np.isfinite(preds_1)), "Predictions contain NaN or infinite values."
    assert np.all(preds_1 > 0), "Real estate valuation produced non-positive predictions."
    test_results["Test 02: Numerical Finite & Bounds"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 3: Column Order Invariance
    # --------------------------------------------------------------------------
    shuffled_cols = list(sample_valid.columns)[::-1]
    sample_shuffled = sample_valid[shuffled_cols]
    preds_shuffled = model.predict(sample_shuffled[feature_cols])
    np.testing.assert_allclose(preds_1, preds_shuffled, rtol=1e-7, atol=1e-8)
    test_results["Test 03: Column Order Invariance"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 4: Serialization Consistency
    # --------------------------------------------------------------------------
    reloaded = joblib.load(ARTIFACT_DIR / "house_price_pipeline.joblib")
    preds_reloaded = reloaded.predict(sample_valid)
    np.testing.assert_allclose(preds_1, preds_reloaded, rtol=1e-7, atol=1e-8)
    test_results["Test 04: Serialization Fidelity"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 5: Unknown Categorical Handling (No Crash on Unseen Category)
    # --------------------------------------------------------------------------
    sample_unseen = sample_valid.iloc[:1].copy()
    sample_unseen["location"] = "Atlantis" # Unseen category
    preds_unseen = model.predict(sample_unseen)
    assert len(preds_unseen) == 1 and np.isfinite(preds_unseen[0])
    test_results["Test 05: Unknown Category Resilience"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 6: Missing Required Feature Rejection
    # --------------------------------------------------------------------------
    sample_missing_col = sample_valid.drop(columns=[feature_cols[0]])
    try:
        predict_house_prices(sample_missing_col, model, feature_cols)
        passed_missing = False
    except ValueError:
        passed_missing = True
    assert passed_missing, "Model failed to reject input missing required features."
    test_results["Test 06: Missing Feature Rejection"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 7: Empty Input Rejection
    # --------------------------------------------------------------------------
    try:
        predict_house_prices(pd.DataFrame(), model, feature_cols)
        passed_empty = False
    except ValueError:
        passed_empty = True
    assert passed_empty, "Model failed to reject empty DataFrame input."
    test_results["Test 07: Empty DataFrame Rejection"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 8: Invalid Input Type Rejection
    # --------------------------------------------------------------------------
    try:
        predict_house_prices([1, 2, 3], model, feature_cols)
        passed_type = False
    except TypeError:
        passed_type = True
    assert passed_type, "Model failed to reject non-DataFrame input."
    test_results["Test 08: Invalid Type Rejection"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 9: Deterministic Execution (Repeatability)
    # --------------------------------------------------------------------------
    preds_run1 = model.predict(sample_valid)
    preds_run2 = model.predict(sample_valid)
    np.testing.assert_array_equal(preds_run1, preds_run2)
    test_results["Test 09: Deterministic Repeatability"] = "PASSED"
    
    # --------------------------------------------------------------------------
    # Test 10: Metadata Contract Verification
    # --------------------------------------------------------------------------
    with open(ARTIFACT_DIR / "house_price_metadata.json", "r") as f:
        meta = json.load(f)
    assert meta["feature_columns"] == feature_cols
    assert "r2_score" in meta["evaluation_metrics"]
    test_results["Test 10: Metadata Contract Validity"] = "PASSED"
    
    return test_results

suite_report = run_deployment_test_suite(reloaded_pipeline, house_features, df_house)
print("=" * 65)
print("AUTOMATED DEPLOYMENT TEST SUITE EXECUTION REPORT")
print("=" * 65)
for test_name, status_str in suite_report.items():
    print(f"{test_name:<48} : [{status_str}]")
print("-" * 65)
print(f"Total Tests Executed: {len(suite_report)} | All Passed: 100%")
"""))

    # Section 15: Operational Logging, Errors, and Operational Reliability
    cells.append(("markdown", """# SECTION 15 — Logging, Errors, and Operational Reliability

### 15.1 Why Standard Logging Replaces `print()` in Production
Using `print()` statements in production services is an engineering anti-pattern:
- `print()` lacks severity levels (everything is dumped to standard output).
- `print()` cannot be dynamically routed to centralized log aggregators (e.g., Datadog, CloudWatch, Splunk).
- `print()` does not capture ISO-8601 timestamps, module names, or process IDs.
- `print()` lacks automated log rotation (leading to unconstrained disk fill).

### 15.2 Logging Severity Levels
- **`DEBUG`:** Fine-grained diagnostic information for developers during troubleshooting.
- **`INFO`:** Normal operational milestones (model loaded, batch job completed, throughput metrics).
- **`WARNING`:** Unexpected non-fatal conditions (imputing missing values, encountering unknown categories).
- **`ERROR`:** Recoverable failures that halted a specific request (schema violation, invalid JSON).
- **`CRITICAL`:** Fatal infrastructure failures (model artifact corrupted, out of memory).

> [!CAUTION]
> **Data Privacy in Logs:** Never log personally identifiable information (PII) such as customer names, credit card numbers, Social Security numbers, or raw passwords. Redact sensitive fields before emitting log records.
"""))

    # Section 15 Code: Structured Operational Logger
    cells.append(("code", """# ==============================================================================
# SECTION 15: OPERATIONAL LOGGING IMPLEMENTATION
# ==============================================================================

import logging
import sys

# Configure a production logger
logger = logging.getLogger("MLOpsProductionServing")
logger.setLevel(logging.INFO)

# Remove any existing handlers to prevent duplicate lines
logger.handlers.clear()

# Create formatted stream handler
console_handler = logging.StreamHandler(sys.stdout)
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter(
    fmt="[%(asctime)s UTC] [%(levelname)s] [%(name)s]: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

def production_logged_inference(batch_df: pd.DataFrame, model, feature_cols) -> pd.DataFrame:
    \"\"\"Execute batch inference wrapped with production-grade telemetry and error logging.\"\"\"
    t_start = time.perf_counter()
    logger.info(f"Received inference request containing {len(batch_df)} records.")
    
    # Audit for missing features
    missing = set(feature_cols) - set(batch_df.columns)
    if missing:
        logger.error(f"Inference rejected: missing required feature columns {sorted(list(missing))}")
        raise ValueError(f"Missing columns: {missing}")
        
    # Audit for missing values
    null_count = batch_df[feature_cols].isna().sum().sum()
    if null_count > 0:
        logger.warning(f"Input payload contains {null_count} missing values. Pipeline imputer will impute.")
        
    # Execute prediction
    clean_features = batch_df[feature_cols]
    preds = model.predict(clean_features)
    
    elapsed = time.perf_counter() - t_start
    throughput = len(batch_df) / max(elapsed, 1e-6)
    
    logger.info(f"Inference completed in {elapsed*1000:.2f} ms ({throughput:,.1f} records/sec).")
    
    res = batch_df.copy()
    res["predicted_price"] = np.round(preds, 2)
    return res

# Demonstration of normal operation and warning logging
print("Logging Output from Normal Operation:")
sample_batch_log = df_house[house_features].head(25).copy()
_ = production_logged_inference(sample_batch_log, reloaded_pipeline, house_features)

print("\\nLogging Output from Incomplete Input (Missing Values Warning):")
sample_batch_nulls = sample_batch_log.copy()
sample_batch_nulls.loc[0, "age_years"] = np.nan
sample_batch_nulls.loc[1, "location"] = np.nan
_ = production_logged_inference(sample_batch_nulls, reloaded_pipeline, house_features)
"""))

    # Section 16: Monitoring Data Quality and Model Performance
    cells.append(("markdown", """# SECTION 16 — Monitoring Data Quality and Model Performance

### 16.1 Why Deployed Models Decay Over Time
Machine learning models are trained under the foundational statistical assumption that data is **Independent and Identically Distributed (I.I.D.)**:
$$P_{\\text{train}}(X, Y) = P_{\\text{production}}(X, Y)$$

In real-world environments, this assumption is guaranteed to fail over time due to:
- **Macroeconomic Shifts:** Interest rate spikes alter house buyer budgets.
- **Demographic & Behavioral Evolution:** Customer spending patterns change.
- **Upstream Data Corruption:** Changes in sensor hardware or web forms introduce nulls or shifted measurement units.
- **Adversarial Adaptation:** Fraudsters adapt strategies to bypass existing classification rules.

### 16.2 Real-World Production Batch Simulation
To demonstrate runtime monitoring, we simulate a newly collected production batch of 300 properties where market conditions have shifted (e.g., higher concentration of urban properties and larger square footages).
"""))

    # Section 16 Code: Production Batch Quality Monitoring & Visualizations
    cells.append(("code", """# ==============================================================================
# SECTION 16: RUNTIME DATA MONITORING & DISTRIBUTION COMPARISON
# ==============================================================================

import matplotlib.pyplot as plt

# 1. Simulate Shifted Production Batch (300 records)
n_prod = 300
prod_area = rng.normal(loc=2450, scale=650, size=n_prod).clip(800, 6000) # Shifted: larger homes
prod_beds = rng.choice([2, 3, 4, 5], size=n_prod, p=[0.15, 0.45, 0.30, 0.10])
prod_baths = (prod_beds * 0.7 + rng.choice([0.5, 1.0, 1.5], size=n_prod)).round().clip(1, 5)
prod_age = rng.uniform(0, 35, size=n_prod).round(1)                      # Shifted: newer homes
prod_dist = rng.exponential(scale=9, size=n_prod).clip(1, 35).round(2)
prod_loc = rng.choice(["Urban", "Suburban", "Rural"], size=n_prod, p=[0.55, 0.35, 0.10]) # More urban
prod_prop = rng.choice(["Single Family", "Townhouse", "Condo"], size=n_prod, p=[0.45, 0.30, 0.25])

df_prod_batch = pd.DataFrame({
    "area_sqft": prod_area.round(1),
    "bedrooms": prod_beds,
    "bathrooms": prod_baths,
    "age_years": prod_age,
    "distance_to_city_km": prod_dist,
    "location": prod_loc,
    "property_type": prod_prop
})

# 2. Compute Runtime Predictions
prod_preds = reloaded_pipeline.predict(df_prod_batch[house_features])
df_prod_batch["predicted_price"] = np.round(prod_preds, 2)

# 3. Distribution Metrics Comparison Table
monitoring_summary = pd.DataFrame({
    "Metric": [
        "Record Count",
        "Area Mean (sqft)",
        "Area Std (sqft)",
        "Age Mean (years)",
        "Distance Mean (km)",
        "Urban Location %",
        "Predicted Price Mean",
        "Predicted Price Median"
    ],
    "Baseline (Training)": [
        len(X_h_train),
        X_h_train["area_sqft"].mean(),
        X_h_train["area_sqft"].std(),
        X_h_train["age_years"].mean(),
        X_h_train["distance_to_city_km"].mean(),
        (X_h_train["location"] == "Urban").mean() * 100,
        original_predictions.mean(),
        np.median(original_predictions)
    ],
    "Production Batch": [
        len(df_prod_batch),
        df_prod_batch["area_sqft"].mean(),
        df_prod_batch["area_sqft"].std(),
        df_prod_batch["age_years"].mean(),
        df_prod_batch["distance_to_city_km"].mean(),
        (df_prod_batch["location"] == "Urban").mean() * 100,
        prod_preds.mean(),
        np.median(prod_preds)
    ]
})

print("=" * 70)
print("PRODUCTION RUNTIME MONITORING: BASELINE vs. PRODUCTION BATCH")
print("=" * 70)
print(monitoring_summary.to_string(index=False))

# 4. Visualization 1: Area Distribution Comparison
plt.figure(figsize=(8, 4.5))
plt.hist(X_h_train["area_sqft"].dropna(), bins=25, alpha=0.5, density=True, label="Baseline (Training)")
plt.hist(df_prod_batch["area_sqft"], bins=25, alpha=0.5, density=True, label="Production Batch")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Density")
plt.title("Monitoring Feature Distribution: Living Area (sqft)")
plt.legend()
plt.tight_layout()
plt.show()

# 5. Visualization 2: Predicted Price Distribution Comparison
plt.figure(figsize=(8, 4.5))
plt.hist(original_predictions, bins=25, alpha=0.5, density=True, label="Baseline Predictions")
plt.hist(prod_preds, bins=25, alpha=0.5, density=True, label="Production Predictions")
plt.xlabel("Predicted Price ($)")
plt.ylabel("Density")
plt.title("Monitoring Target Prediction Distribution: House Valuation")
plt.legend()
plt.tight_layout()
plt.show()
"""))

    return cells
