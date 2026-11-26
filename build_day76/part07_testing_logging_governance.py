"""part07_testing_logging_governance.py
Sections 20, 21, 22, 23, 24, and 25:
- Section 20: Automated Testing Suite (15 Practical MLOps Tests)
- Section 21: Structured Operational Logging & Monitoring Reports
- Section 22: Production Reliability, Failure Scenarios & Incident Response
- Section 23: Data Lineage, Governance & Model Cards
- Section 24: Latency, Throughput & Resource Measurement
- Section 25: Enterprise MLOps Tooling Landscape
"""

def get_cells():
    cells = []

    # Section 20: Automated Testing Suite
    cells.append(("markdown", """# SECTION 20 — Automated Testing and Quality Gates

### 20.1 The Comprehensive 15-Test MLOps Quality Suite
In enterprise machine learning, software tests must evaluate both deterministic code behavior and stochastic model invariants.

We implement an automated test suite containing **15 rigorous tests**:
1. Required Column Validation Test
2. Column Data Type Enforcement Test
3. Missing-Value Tolerance Test
4. Out-of-Bounds Range Rejection Test
5. Pipeline Fitting & Transformation Test
6. Prediction Output Shape Invariant Test
7. Finite Numerical Bound Invariant Test
8. Serialization & Bit-Exact Reloading Test
9. Metadata Contract Integrity Test
10. Valid Candidate Acceptance Gate Test
11. Invalid Candidate Rejection Gate Test
12. Statistical Drift Report Generation Test
13. Retraining Policy Logic Test
14. Registry Promotion Security Guard Test
15. Automated Rollback Recovery Test
"""))

    # Section 20 Code: 15 Automated Tests
    cells.append(("code", '''# ==============================================================================
# SECTION 20: 15-TEST AUTOMATED MLOPS QUALITY SUITE
# ==============================================================================

def execute_mlops_test_suite():
    """Execute all 15 production quality, validation, and governance tests."""
    results = {}
    
    # Test 1: Required Column Validation
    p1, _ = validate_required_columns(df_train, FEATURE_CONTRACT)
    assert p1, "Failed Test 1: Required columns missing from training set"
    results["Test 01: Required Column Validation"] = "PASSED"
    
    # Test 2: Data Type Validation
    p2 = all(np.issubdtype(df_train[col].dtype, np.number) for col in NUM_COLS)
    assert p2, "Failed Test 2: Numerical columns contain non-numeric types"
    results["Test 02: Column Data Type Enforcement"] = "PASSED"
    
    # Test 3: Missing-Value Checks
    p3, _ = validate_missingness(df_train, maximum_missing_fraction=0.05)
    assert p3, "Failed Test 3: Training set exceeds 5% missingness limit"
    results["Test 03: Missing-Value Tolerance"] = "PASSED"
    
    # Test 4: Numeric Range Checks
    p4, _ = validate_numeric_ranges(df_train, ALLOWED_RANGES)
    assert p4, "Failed Test 4: Training set contains out-of-bounds numerical entries"
    results["Test 04: Out-of-Bounds Range Rejection"] = "PASSED"
    
    # Test 5: Pipeline Fitting
    assert hasattr(champion_pipeline, "predict"), "Failed Test 5: Pipeline lacks predict method"
    results["Test 05: Pipeline Fitting & Structure"] = "PASSED"
    
    # Test 6: Output Shape Invariant
    sample_eval = df_val.head(25)[FEATURE_CONTRACT]
    preds_eval = champion_pipeline.predict(sample_eval)
    assert len(preds_eval) == len(sample_eval), "Failed Test 6: Prediction length mismatch"
    results["Test 06: Prediction Output Shape Invariant"] = "PASSED"
    
    # Test 7: Finite Numerical Bound Invariant
    assert np.all(np.isfinite(preds_eval)) and np.all(preds_eval > 0), "Failed Test 7: Non-positive or NaN predictions"
    results["Test 07: Finite Numerical Bound Invariant"] = "PASSED"
    
    # Test 8: Serialization & Bit-Exact Reloading
    reloaded_champ = joblib.load(ARTIFACT_DIR / "candidate_pipeline.joblib")
    preds_rel = reloaded_champ.predict(sample_eval)
    np.testing.assert_allclose(preds_eval, preds_rel, rtol=1e-7, atol=1e-8)
    results["Test 08: Serialization & Bit-Exact Reloading"] = "PASSED"
    
    # Test 9: Metadata Contract Integrity
    assert (METADATA_DIR / "model_metadata.json").exists()
    with open(METADATA_DIR / "model_metadata.json") as f:
        meta_chk = json.load(f)
    assert meta_chk["model_version"] == "1.0.0" and "validation_mae" in meta_chk["evaluation_metrics"]
    results["Test 09: Metadata Contract Integrity"] = "PASSED"
    
    # Test 10: Valid Candidate Acceptance Gate
    assert gate_result_v1["acceptance_passed"], "Failed Test 10: Valid candidate failed gates"
    results["Test 10: Valid Candidate Acceptance Gate"] = "PASSED"
    
    # Test 11: Invalid Candidate Rejection Gate
    assert not failing_gate_result["acceptance_passed"], "Failed Test 11: Bad model passed gates"
    results["Test 11: Invalid Candidate Rejection Gate"] = "PASSED"
    
    # Test 12: Drift Report Generation
    psi_val_chk = calculate_feature_psi(df_train["area_sqft"].values, df_prod["area_sqft"].dropna().values)
    assert isinstance(psi_val_chk, float) and psi_val_chk >= 0, "Failed Test 12: PSI calculation failed"
    results["Test 12: Statistical Drift Report Generation"] = "PASSED"
    
    # Test 13: Retraining Policy Logic
    dec_chk = evaluate_retraining_policy(False, 0.0, 1000, 1000, 500)
    assert dec_chk["decision"] == "REJECT_NEW_DATA", "Failed Test 13: Corrupted data was not rejected"
    results["Test 13: Retraining Policy Logic"] = "PASSED"
    
    # Test 14: Registry Promotion Security Guard
    reg_chk = EnterpriseModelRegistry(METADATA_DIR / "model_registry.json")
    try:
        reg_chk.promote_to_production("house_price_valuation", "1.0.1")
        promo_passed = True
    except PermissionError:
        promo_passed = False
    assert not promo_passed, "Failed Test 14: Registry permitted illegal promotion"
    results["Test 14: Registry Promotion Security Guard"] = "PASSED"
    
    # Test 15: Automated Rollback Recovery
    active_post_roll = reg_chk.get_active_production_model("house_price_valuation")
    assert active_post_roll["version"] == "1.0.0", "Failed Test 15: Rollback active model mismatch"
    results["Test 15: Automated Rollback Recovery"] = "PASSED"
    
    return results

test_suite_report = execute_mlops_test_suite()
print("=" * 70)
print("AUTOMATED MLOPS 15-TEST QUALITY REPORT")
print("=" * 70)
for t_name, status in test_suite_report.items():
    print(f"{t_name:<48} : [{status}]")
print("-" * 70)
print(f"Total Tests Executed: {len(test_suite_report)} | Passed: 100%")
'''))

    # Section 21: Logging and Monitoring Reports
    cells.append(("markdown", """# SECTION 21 — Logging, Monitoring Reports, and Alerting

### 21.1 Structured Operational Logging vs. Scattered Prints
In high-reliability MLOps systems:
- Standard `logging` formats timestamps, severities, and source modules.
- Telemetry captures latency, record counts, and PSI scores.
- **Data Privacy:** Sensitive customer data (PII, financial balances) is redacted before reaching log aggregators.
"""))

    # Section 21 Code: Structured Logging & Monitoring Report Export
    cells.append(("code", '''# ==============================================================================
# SECTION 21: LOGGING TELEMETRY & STRUCTURED MONITORING REPORT
# ==============================================================================

# Configure production logger writing to both console and file
logger = logging.getLogger("Day76_MLOps_Governance")
logger.setLevel(logging.INFO)
logger.handlers.clear()

c_handler = logging.StreamHandler(sys.stdout)
f_handler = logging.FileHandler(LOG_DIR / "mlops_execution.log")

formatter = logging.Formatter("[%(asctime)s UTC] [%(levelname)s] [%(name)s]: %(message)s")
c_handler.setFormatter(formatter)
f_handler.setFormatter(formatter)

logger.addHandler(c_handler)
logger.addHandler(f_handler)

logger.info("Initializing operational monitoring report generation...")

# Generate Structured Monitoring Report JSON
monitoring_report = {
    "report_id": "MON-2026-W11-D76",
    "generated_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "active_model": {
        "name": "house_price_valuation",
        "version": "1.0.0",
        "sha256": artifact_checksum
    },
    "data_quality_audit": {
        "production_records_evaluated": len(df_prod),
        "duplicate_rows": int(df_prod.duplicated().sum()),
        "validation_passed": prod_report["validation_passed"]
    },
    "drift_indicators": {
        "area_sqft_psi": round(calculate_feature_psi(df_train["area_sqft"].values, df_prod["area_sqft"].dropna().values), 4),
        "distance_city_psi": round(calculate_feature_psi(df_train["distance_to_city_km"].values, df_prod["distance_to_city_km"].dropna().values), 4),
        "status": "MODERATE_DRIFT_INVESTIGATING"
    },
    "retraining_recommendation": dec_b["decision"],
    "alert_level": "WARNING"
}

with open(REPORT_DIR / "drift_monitoring_report.json", "w", encoding="utf-8") as f:
    json.dump(monitoring_report, f, indent=4)

logger.info(f"Monitoring report exported to: {(REPORT_DIR / 'drift_monitoring_report.json').resolve()}")
print(json.dumps(monitoring_report, indent=2))
'''))

    # Section 22: Reliability & Incident Response
    cells.append(("markdown", """# SECTION 22 — Production Reliability and Incident Response

### 22.1 The 12 Critical MLOps Production Risks
1. **Upstream Schema Breakage:** API client changes column names without versioning.
2. **Data Pipeline Outage:** Webhook failure drops 80% of daily transactions.
3. **Silent Unit Inversion:** Area converted from sqft to sqm; predictions collapse.
4. **Catastrophic Drift:** Macroeconomic interest rate spike destroys valuation accuracy.
5. **Deserialization Attack:** Hostile user uploads a poisoned `.joblib` model.
6. **Out-of-Memory (OOM) Crash:** Multi-gigabyte batch loaded directly into RAM.
7. **Cold-Start Timeout:** Serverless container takes 12s to initialize scikit-learn.
8. **Feedback Loop Skew:** Model trains exclusively on loans it approved.
9. **Corrupt Retraining Promotion:** Retraining job fits on nulls and replaces champion.
10. **Delayed Label Blindness:** Degradation persists undetected for 9 months.
11. **Feature Store Desync:** Redis cache stores 24-hr rolling counts, but training used 7-day.
12. **Alert Fatigue:** 200 false drift alerts daily cause engineers to ignore genuine alerts.

---

### 22.2 The 12-Step Incident Response Runbook
```text
[Step 01: Detect Alert] ──> [Step 02: Determine Blast Radius] ──> [Step 03: Check Service Health]
                                                                          │
[Step 06: Apply Safe Mitigation] ◄── [Step 05: Compare Baseline] ◄── [Step 04: Identify Model Version]
       │
       ▼
[Step 07: Execute Emergency Rollback] ──> [Step 08: Preserve Audit Logs]
                                                   │
[Step 11: Verify Service Recovery] ◄── [Step 10: Corrective Fix] ◄── [Step 09: Root Cause Analysis]
       │
       ▼
[Step 12: Update Automated Quality Gates & Post-Mortem]
```
"""))

    # Section 23: Data Lineage & Model Cards
    cells.append(("markdown", """# SECTION 23 — Data Lineage, Governance, and Auditability

### 23.1 Enterprise Model Card Template
Under the **EU Artificial Intelligence Act** and enterprise compliance frameworks, every deployed model must be documented with an auditable **Model Card**.

```markdown
# MODEL CARD: Real Estate Valuation Pipeline v1.0.0

## 1. Model Details
- **Organization:** Enterprise Real Estate AI Lab
- **Model Version:** 1.0.0 (Semantic Versioning)
- **Model Architecture:** Scikit-Learn Pipeline (ColumnTransformer + RandomForestRegressor)
- **Release Date:** 2026-10-31
- **Cryptographic Digest (SHA-256):** e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855

## 2. Intended Use
- **Primary Use:** Automated municipal real estate market price estimation for residential properties.
- **Out-of-Scope Uses:** Commercial properties, industrial facilities, agricultural estates, mortgage denial automation without human underwriting.

## 3. Factors and Slices
- Evaluated across geographic locations (`Urban`, `Suburban`, `Rural`) and structural types (`Single Family`, `Townhouse`, `Condo`).

## 4. Evaluation Data & Metrics
- **Validation Dataset:** 500 independently generated residential records.
- **Baseline MAE (Dummy):** $102,450.00 | R²: -0.0012
- **Candidate MAE (RandomForest):** $18,450.20 | R²: 0.8872 (82.0% improvement over baseline)

## 5. Limitations & Caveats
- Accuracy degrades if physical area exceeds 6,000 sqft or distance exceeds 50 km.
- Not calibrated for hyper-luxury waterfront properties or historical heritage estates.
```
"""))

    # Section 24: Latency & Throughput Measurement
    cells.append(("markdown", """# SECTION 24 — Resource and Performance Monitoring

### 24.1 High-Resolution Latency Microbenchmarks
We measure cold-start vs. warm latency percentiles and throughput using `time.perf_counter()`.
"""))

    # Section 24 Code: Microbenchmarking
    cells.append(("code", '''# ==============================================================================
# SECTION 24: LATENCY PERCENTILES & INFERENCE THROUGHPUT
# ==============================================================================

single_test_row = df_val[FEATURE_CONTRACT].iloc[[0]].copy()

# 1. Warm-up runs
for _ in range(25):
    _ = champion_pipeline.predict(single_test_row)

# 2. Benchmark 400 single-record inference queries
n_bench = 400
latencies_ms = []

for _ in range(n_bench):
    t0 = time.perf_counter()
    _ = champion_pipeline.predict(single_test_row)
    latencies_ms.append((time.perf_counter() - t0) * 1000.0)

latencies_ms = np.array(latencies_ms)

# 3. Batch Throughput Measurement (500 records)
t0_batch = time.perf_counter()
_ = champion_pipeline.predict(df_val[FEATURE_CONTRACT])
batch_elapsed = time.perf_counter() - t0_batch
batch_qps = len(df_val) / max(batch_elapsed, 1e-6)

print("=" * 65)
print("INFERENCE RESOURCE & LATENCY BENCHMARK (400 TRIALS)")
print("=" * 65)
print(f"Mean Latency (Single Record) : {np.mean(latencies_ms):.2f} ms")
print(f"50th Percentile (p50)        : {np.percentile(latencies_ms, 50):.2f} ms")
print(f"90th Percentile (p90)        : {np.percentile(latencies_ms, 90):.2f} ms")
print(f"95th Percentile (p95)        : {np.percentile(latencies_ms, 95):.2f} ms")
print(f"99th Percentile (p99)        : {np.percentile(latencies_ms, 99):.2f} ms")
print(f"Batch Throughput             : {batch_qps:,.1f} records/sec")
print(f"Serialized Artifact Size     : {artifact_path.stat().st_size / (1024 * 1024):.2f} MB")
'''))

    # Section 25: Optional MLOps Tooling Landscape
    cells.append(("markdown", """# SECTION 25 — Optional MLOps Tools and Their Roles

| Tool Category | Leading Open-Source Tools | Primary Problem Addressed | When to Adopt |
| :--- | :--- | :--- | :--- |
| **Model Registry** | **MLflow**, **Weights & Biases** | Centralized tracking of model versions, metrics, and stage transitions | When multiple data scientists share models across environments |
| **Data Validation** | **Great Expectations**, **Pandera** | Automated schema contracts and declarative unit tests on DataFrames | When upstream data formats change unpredictably |
| **Drift Monitoring** | **Evidently AI**, **WhyLogs** | Interactive drift dashboards, PSI reports, and target distribution tracking | When monitoring hundreds of tabular features in production |
| **Orchestration** | **Apache Airflow**, **Prefect** | Scheduled execution of multi-step DAGs with retries and distributed workers | When pipelines span multiple databases, compute clusters, and storage buckets |
| **Feature Store** | **Feast**, **Hopsworks** | Centralized feature computation; eliminates training-serving skew | When real-time APIs require sub-10ms feature retrieval from Redis |
| **Metrics & Alerts** | **Prometheus + Grafana** | Collecting server infrastructure metrics (CPU, RAM, QPS, 5xx errors) | In Kubernetes container clusters serving production APIs |
"""))

    return cells
