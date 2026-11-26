"""part08_capstone_project.py
Section 26:
- Advanced Capstone: Automated MLOps Lifecycle
  "Automated House-Price ML Lifecycle with Data Validation, Candidate Evaluation, Drift Monitoring, and Model Governance"
"""

def get_cells():
    cells = []

    # Section 26: Capstone Project Introduction
    cells.append(("markdown", """# SECTION 26 — Advanced Capstone: Automated MLOps Lifecycle

### Capstone Architecture: 17-Step Autonomous Machine Learning System
We now synthesize all concepts from Day 75 and Day 76 into a unified, autonomous production workflow executing the complete **17-Step MLOps Lifecycle**:

```
[01 Ingestion] ──> [02 Validation] ──> [03 Preparation] ──> [04 Baseline Train]
                                                                     │
[08 Artifact Store] ◄── [07 Acceptance Gate] ◄── [06 Evaluation] ◄── [05 Candidate Train]
        │
        ▼
[09 Integrity Check] ──> [10 Drift Simulation] ──> [11 Drift Monitoring] ──> [12 Retraining Decision]
                                                                                     │
[16 Automated Tests] ◄── [15 Rollback Test] ◄── [14 Promotion Test] ◄── [13 Registry Update]
        │
        ▼
[17 Final Execution Report JSON]
```
"""))

    # Section 26 Code: The 17-Step Capstone Lifecycle
    cells.append(("code", '''# ==============================================================================
# SECTION 26: ADVANCED CAPSTONE — 17-STEP AUTONOMOUS MLOPS LIFECYCLE
# ==============================================================================

print("=" * 80)
print("EXECUTING 17-STEP AUTONOMOUS MLOPS CAPSTONE WORKFLOW")
print("=" * 80)
t_cap_start = time.perf_counter()

# Step 1: Data Ingestion
cap_df_train = generate_property_records(n_samples=1600, seed=777)
cap_df_val = generate_property_records(n_samples=500, seed=888)
print(f"Step 01 [Data Ingestion]       : Ingested {len(cap_df_train)} train and {len(cap_df_val)} val records.")

# Step 2: Data Validation
val_audit = generate_data_validation_report(
    data=cap_df_train,
    required_cols=FEATURE_CONTRACT + ["price"],
    allowed_ranges=ALLOWED_RANGES,
    allowed_categories=ALLOWED_CATEGORIES
)
assert val_audit["validation_passed"], "Step 2 Failed: Training data failed validation gate!"
print(f"Step 02 [Data Validation]      : Data passed all schema and range gates successfully.")

# Step 3: Data Preparation
cap_preprocessor = build_preprocessing_pipeline(NUM_COLS, CAT_COLS)
print(f"Step 03 [Data Preparation]     : Assembled leakage-safe ColumnTransformer.")

# Step 4: Baseline Training
cap_baseline = Pipeline([("prep", cap_preprocessor), ("model", DummyRegressor(strategy="median"))])
cap_baseline.fit(cap_df_train[FEATURE_CONTRACT], cap_df_train["price"])
cap_base_mae = mean_absolute_error(cap_df_val["price"], cap_baseline.predict(cap_df_val[FEATURE_CONTRACT]))
print(f"Step 04 [Baseline Training]    : Dummy Regressor fitted. Validation MAE = ${cap_base_mae:,.2f}")

# Step 5: Candidate Training
cap_candidate = Pipeline([
    ("prep", cap_preprocessor),
    ("model", RandomForestRegressor(n_estimators=100, max_depth=12, random_state=RANDOM_STATE))
])
cap_candidate.fit(cap_df_train[FEATURE_CONTRACT], cap_df_train["price"])
print(f"Step 05 [Candidate Training]   : RandomForestRegressor candidate fitted successfully.")

# Step 6: Evaluation
cap_preds_val = cap_candidate.predict(cap_df_val[FEATURE_CONTRACT])
cap_cand_mae = mean_absolute_error(cap_df_val["price"], cap_preds_val)
cap_cand_rmse = np.sqrt(mean_squared_error(cap_df_val["price"], cap_preds_val))
cap_cand_r2 = r2_score(cap_df_val["price"], cap_preds_val)
print(f"Step 06 [Model Evaluation]     : Candidate MAE = ${cap_cand_mae:,.2f} | R2 = {cap_cand_r2:.4f}")

# Step 7: Acceptance Gates
cap_gate_res = evaluate_model_acceptance_gates(
    pipeline=cap_candidate,
    validation_df=cap_df_val,
    target_col="price",
    feature_cols=FEATURE_CONTRACT,
    baseline_mae=cap_base_mae,
    max_allowable_mae=35000.0,
    min_improvement_over_baseline_pct=30.0
)
assert cap_gate_res["acceptance_passed"], f"Step 7 Failed: Acceptance gates rejected candidate! {cap_gate_res['failed_checks']}"
print(f"Step 07 [Acceptance Gates]     : Passed all 4 quality gates (Beat baseline by {((cap_base_mae - cap_cand_mae)/cap_base_mae):.1%}).")

# Step 8: Artifact Storage & Metadata
cap_artifact_file = ARTIFACT_DIR / "capstone_candidate_v2.0.0.joblib"
joblib.dump(cap_candidate, cap_artifact_file)
print(f"Step 08 [Artifact Storage]     : Saved serialized pipeline ({cap_artifact_file.stat().st_size:,} bytes).")

# Step 9: Integrity Verification
cap_sha = calculate_sha256(cap_artifact_file)
assert verify_artifact_integrity(cap_artifact_file, cap_sha), "Step 9 Failed: Checksum verification failed!"
print(f"Step 09 [Integrity Check]      : SHA-256 Digest verified: {cap_sha[:16]}...")

# Step 10: Drift Simulation
cap_df_drifted = generate_property_records(n_samples=500, seed=999, area_mean=2600.0, dist_scale=18.0)
print(f"Step 10 [Drift Simulation]     : Injected covariate shift into 500 production records.")

# Step 11: Drift Monitoring
cap_psi_area = calculate_feature_psi(cap_df_train["area_sqft"].values, cap_df_drifted["area_sqft"].values)
cap_ks_stat, cap_ks_p = stats.ks_2samp(cap_df_train["area_sqft"].values, cap_df_drifted["area_sqft"].values)
print(f"Step 11 [Drift Monitoring]     : Feature 'area_sqft' PSI = {cap_psi_area:.4f} | KS p-val = {cap_ks_p:.4e}")

# Step 12: Retraining Decision
cap_retrain_decision = evaluate_retraining_policy(
    validation_passed=True,
    max_feature_psi=cap_psi_area,
    current_mae=cap_cand_mae,
    baseline_mae=cap_cand_mae,
    labeled_samples_available=500
)
print(f"Step 12 [Retraining Policy]    : Decision = [{cap_retrain_decision['decision']}]")

# Step 13: Registry Update
cap_registry = EnterpriseModelRegistry(METADATA_DIR / "model_registry.json")
# Register prior baseline v1.9.0 and set to production
cap_registry.register_candidate(
    model_name="capstone_house_valuation",
    version="1.9.0",
    artifact_path=str(cap_artifact_file),
    sha256=cap_sha,
    metrics={"mae": 22400.0, "r2": 0.8450},
    passed_acceptance=True
)
cap_registry.promote_to_production("capstone_house_valuation", "1.9.0", approver="Historical_Baseline")
print(f"Step 13 [Registry Update]      : Registered and promoted baseline v1.9.0.")

# Step 14: Promotion Simulation
# Register candidate v2.0.0 and promote to production (archiving v1.9.0 automatically)
cap_registry.register_candidate(
    model_name="capstone_house_valuation",
    version="2.0.0",
    artifact_path=str(cap_artifact_file),
    sha256=cap_sha,
    metrics={"mae": round(cap_cand_mae, 2), "r2": round(cap_cand_r2, 4)},
    passed_acceptance=cap_gate_res["acceptance_passed"]
)
cap_registry.promote_to_production("capstone_house_valuation", "2.0.0", approver="Autonomous_MLOps_Engine")
active_cap = cap_registry.get_active_production_model("capstone_house_valuation")
assert active_cap["version"] == "2.0.0"
print(f"Step 14 [Promotion Simulation] : Model v2.0.0 successfully promoted to Active Production (v1.9.0 archived).")

# Step 15: Rollback Simulation
recovered = trigger_emergency_model_rollback("capstone_house_valuation", cap_registry)
assert recovered["version"] == "1.9.0", "Rollback failed to restore baseline v1.9.0!"
print(f"Step 15 [Rollback Simulation]  : Verified recovery to version v{recovered['version']}.")

# Step 16: Automated Testing
cap_test_sample = cap_df_val.head(10)[FEATURE_CONTRACT]
cap_test_preds = cap_candidate.predict(cap_test_sample)
assert len(cap_test_preds) == 10 and np.all(np.isfinite(cap_test_preds))
print(f"Step 16 [Automated Testing]    : All runtime smoke and boundary assertions passed.")

# Step 17: Final Report Generation
capstone_report = {
    "project_name": "Autonomous_House_Price_Lifecycle",
    "execution_status": "COMPLETED_SUCCESSFULLY",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "training_records": len(cap_df_train),
    "validation_records": len(cap_df_val),
    "baseline_mae": round(cap_base_mae, 2),
    "candidate_mae": round(cap_cand_mae, 2),
    "candidate_r2": round(cap_cand_r2, 4),
    "relative_improvement_pct": round(((cap_base_mae - cap_cand_mae)/cap_base_mae)*100, 2),
    "artifact_sha256": cap_sha,
    "drift_audit": {
        "feature": "area_sqft",
        "psi": round(cap_psi_area, 4),
        "ks_pvalue": f"{cap_ks_p:.4e}",
        "recommendation": cap_retrain_decision["decision"]
    },
    "registry_active_version": cap_registry.get_active_production_model("capstone_house_valuation")["version"],
    "total_execution_seconds": round(time.perf_counter() - t_cap_start, 2)
}

cap_report_file = REPORT_DIR / "lifecycle_execution_report.json"
with open(cap_report_file, "w", encoding="utf-8") as f:
    json.dump(capstone_report, f, indent=4)

print(f"Step 17 [Final Reporting]      : Emitted final report to {cap_report_file.name}")
print("=" * 80)
print(f"CAPSTONE LIFECYCLE COMPLETED IN {capstone_report['total_execution_seconds']} SECONDS.")
print("=" * 80)
print(json.dumps(capstone_report, indent=2))
'''))

    return cells
