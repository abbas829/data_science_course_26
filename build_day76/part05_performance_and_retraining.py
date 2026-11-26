"""part05_performance_and_retraining.py
Sections 13, 14, and 15:
- Section 13: Monitoring Model Performance with Delayed Ground Truth & Slicing
- Section 14: Evidence-Based Automated Retraining Strategies
- Section 15: Build an Automated End-to-End MLOps Workflow
"""

def get_cells():
    cells = []

    # Section 13: Monitoring Model Performance
    cells.append(("markdown", """# SECTION 13 — Monitoring Model Performance

### 13.1 The Reality of Delayed Ground-Truth Feedback
Monitoring feature distributions (PSI, KS-tests) is essential, but evaluating true model predictive quality requires **ground-truth labels** ($Y_{\\text{true}}$).

In most enterprise domains, labels arrive with significant latency:
- **Real Estate:** 30 to 90 days after listing before the municipal deed is finalized.
- **Credit Lending:** 12 to 36 months to observe whether a borrower defaults.
- **Fraud Detection:** 60 to 120 days for cardholders to submit formal disputes.

### 13.2 Subgroup (Slice) Performance Auditing
Global metrics (such as aggregate MAE) can conceal catastrophic performance degradation within specific segments. A responsible monitoring system must calculate metrics partitioned across key business slices (e.g., by `location` and `property_type`).
"""))

    # Section 13 Code: Performance Monitoring & Slicing
    cells.append(("code", '''# ==============================================================================
# SECTION 13: PERFORMANCE AUDITING ACROSS SLICES WITH DELAYED GROUND TRUTH
# ==============================================================================

# Simulate arrival of ground-truth prices for our production batch after deed registration
# Market shifted slightly (concept drift in urban & condo sectors)
df_prod_labeled = df_prod.dropna(subset=["price"]).copy()
prod_preds = champion_pipeline.predict(df_prod_labeled[FEATURE_CONTRACT])
df_prod_labeled["predicted_price"] = prod_preds
df_prod_labeled["error"] = np.abs(df_prod_labeled["price"] - prod_preds)

# 1. Global Performance Metrics
global_prod_mae = mean_absolute_error(df_prod_labeled["price"], prod_preds)
global_prod_r2 = r2_score(df_prod_labeled["price"], prod_preds)

print("=" * 70)
print("REALIZED PRODUCTION PERFORMANCE AUDIT (DELAYED LABELS)")
print("=" * 70)
print(f"Baseline Validation MAE  : ${training_result['candidate_metrics']['mae']:,.2f}")
print(f"Realized Production MAE  : ${global_prod_mae:,.2f}")
print(f"Realized Production R2   : {global_prod_r2:.4f}")

# 2. Slice-Based Performance Breakdown (By Location & Property Type)
slice_location = df_prod_labeled.groupby("location").apply(
    lambda g: pd.Series({
        "sample_count": len(g),
        "mae": round(mean_absolute_error(g["price"], g["predicted_price"]), 2),
        "r2": round(r2_score(g["price"], g["predicted_price"]), 4)
    })
).reset_index()

slice_property = df_prod_labeled.groupby("property_type").apply(
    lambda g: pd.Series({
        "sample_count": len(g),
        "mae": round(mean_absolute_error(g["price"], g["predicted_price"]), 2),
        "r2": round(r2_score(g["price"], g["predicted_price"]), 4)
    })
).reset_index()

print("\\nPerformance Slices by Location:")
print(slice_location.to_string(index=False))
print("\\nPerformance Slices by Property Type:")
print(slice_property.to_string(index=False))
'''))

    # Section 14: Automated Retraining Strategies
    cells.append(("markdown", """# SECTION 14 — Automated Retraining Strategies

### 14.1 Why Blind Scheduled Retraining Is an Engineering Anti-Pattern
Many teams configure a naive cron job: *"Retrain the model every Sunday at 2 AM."* 

**Why blind scheduled retraining is dangerous:**
1. **Corrupted Data Ingestion:** If an upstream ETL job suffered a silent failure, the job trains on corrupted data and automatically overwrites a healthy production model.
2. **Catastrophic Feedback Loops:** Models that approve loans or select ads influence future data collection (survivorship bias). Blind retraining amplifies historical biases.
3. **No Performance Benefit:** If the underlying physical relationship has not drifted, retraining merely burns compute, adds operational complexity, and risks introducing variance.

---

### 14.2 Evidence-Based Retraining Decision Matrix
Retraining must be governed by an explicit decision function that synthesizes multiple telemetry signals:

| Operational Condition | Recommended Action |
| :--- | :--- |
| Schema violation or corrupted inputs detected | `REJECT_NEW_DATA` |
| Input drift detected (PSI > 0.25) but performance stable | `INVESTIGATE` |
| Verified performance degradation with valid ground truth | `RETRAIN_CANDIDATE` |
| Metrics stable, inputs stable, zero contract violations | `NO_ACTION` |
"""))

    # Section 14 Code: Retraining Decision Function
    cells.append(("code", '''# ==============================================================================
# SECTION 14: EVIDENCE-BASED RETRAINING POLICY IMPLEMENTATION
# ==============================================================================

def evaluate_retraining_policy(
    validation_passed: bool,
    max_feature_psi: float,
    current_mae: float,
    baseline_mae: float,
    labeled_samples_available: int,
    min_labeled_samples_required: int = 250,
    mae_degradation_tolerance_pct: float = 15.0
) -> Dict[str, Any]:
    """Synthesize data quality, drift, and performance telemetry to recommend retraining action."""
    
    # Check 1: Data Integrity Gate
    if not validation_passed:
        return {
            "decision": "REJECT_NEW_DATA",
            "justification": "Input data failed schema or boundary validation contracts. Retraining blocked.",
            "requires_human_review": True
        }
        
    # Check 2: Sample Size Gate
    if labeled_samples_available < min_labeled_samples_required:
        return {
            "decision": "NO_ACTION",
            "justification": f"Insufficient labeled records for statistical retraining ({labeled_samples_available} < {min_labeled_samples_required}).",
            "requires_human_review": False
        }
        
    # Check 3: Performance Degradation Gate
    degradation_pct = ((current_mae - baseline_mae) / baseline_mae) * 100.0
    
    if degradation_pct > mae_degradation_tolerance_pct:
        return {
            "decision": "RETRAIN_CANDIDATE",
            "justification": f"Model performance degraded by {degradation_pct:.1f}% (exceeds {mae_degradation_tolerance_pct}% tolerance).",
            "requires_human_review": False
        }
        
    # Check 4: Significant Drift without Performance Decay
    if max_feature_psi >= 0.25:
        return {
            "decision": "INVESTIGATE",
            "justification": f"Significant covariate shift detected (PSI={max_feature_psi:.2f}), but predictive accuracy is within acceptable bounds.",
            "requires_human_review": True
        }
        
    return {
        "decision": "NO_ACTION",
        "justification": "System is operating within normal parameters. Inputs and accuracy are stable.",
        "requires_human_review": False
    }

# Demonstration across multiple operational scenarios
print("=" * 70)
print("EVIDENCE-BASED RETRAINING POLICY EVALUATIONS")
print("=" * 70)

# Scenario A: Corrupted Data
dec_a = evaluate_retraining_policy(validation_passed=False, max_feature_psi=0.05, current_mae=18000, baseline_mae=18000, labeled_samples_available=500)
print(f"Scenario A [Corrupted Data]     : Decision = [{dec_a['decision']}]")
print(f"  Reason: {dec_a['justification']}")

# Scenario B: Significant Drift with Verified Performance Loss
dec_b = evaluate_retraining_policy(validation_passed=True, max_feature_psi=0.32, current_mae=24500, baseline_mae=18000, labeled_samples_available=500)
print(f"\\nScenario B [Performance Decay]  : Decision = [{dec_b['decision']}]")
print(f"  Reason: {dec_b['justification']}")

# Scenario C: Stable System
dec_c = evaluate_retraining_policy(validation_passed=True, max_feature_psi=0.04, current_mae=18200, baseline_mae=18000, labeled_samples_available=500)
print(f"\\nScenario C [Normal Operation]   : Decision = [{dec_c['decision']}]")
print(f"  Reason: {dec_c['justification']}")
'''))

    # Section 15: Build an Automated MLOps Workflow
    cells.append(("markdown", """# SECTION 15 — Build an Automated MLOps Workflow

### 15.1 The Automated Pipeline Coordinator
We now implement an automated pipeline orchestrator function (`run_ml_workflow`) that coordinates:
1. Ingestion of raw training and validation data.
2. Execution of data validation firewalls.
3. Automated training of baseline and candidate pipelines.
4. Evaluation across acceptance gates.
5. Cryptographic hashing and metadata generation.
6. Conditional artifact persistence.
7. Emission of a structured execution report.
"""))

    # Section 15 Code: Automated MLOps Workflow Coordinator
    cells.append(("code", '''# ==============================================================================
# SECTION 15: COMPLETE MLOPS WORKFLOW COORDINATOR IMPLEMENTATION
# ==============================================================================

def run_ml_workflow(
    training_data: pd.DataFrame,
    validation_data: pd.DataFrame,
    configuration: Dict[str, Any]
) -> Dict[str, Any]:
    """Execute the end-to-end automated MLOps training, validation, and gating lifecycle."""
    workflow_start = time.perf_counter()
    report = {
        "execution_id": hashlib.md5(str(time.time()).encode()).hexdigest()[:8],
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "workflow_status": "FAILED",
        "stages": {}
    }
    
    # Stage 1: Data Validation Gate
    val_report = generate_data_validation_report(
        data=training_data,
        required_cols=configuration["feature_columns"] + [configuration["target_column"]],
        allowed_ranges=configuration["allowed_ranges"],
        allowed_categories=configuration["allowed_categories"]
    )
    report["stages"]["data_validation"] = {
        "passed": val_report["validation_passed"],
        "rows": val_report["total_rows"]
    }
    
    if not val_report["validation_passed"]:
        report["failure_reason"] = "Data validation gate failed."
        return report
        
    # Stage 2: Automated Model Training
    train_res = train_candidate_model(
        training_data=training_data,
        validation_data=validation_data,
        target_column=configuration["target_column"],
        feature_columns=configuration["feature_columns"],
        numeric_features=configuration["numeric_features"],
        categorical_features=configuration["categorical_features"],
        model_version=configuration["model_version"]
    )
    report["stages"]["model_training"] = {
        "algorithm": train_res["algorithm"],
        "baseline_mae": train_res["baseline_metrics"]["mae"],
        "candidate_mae": train_res["candidate_metrics"]["mae"]
    }
    
    # Stage 3: Model Acceptance Gate
    gate_res = evaluate_model_acceptance_gates(
        pipeline=train_res["fitted_pipeline"],
        validation_df=validation_data,
        target_col=configuration["target_column"],
        feature_cols=configuration["feature_columns"],
        baseline_mae=train_res["baseline_metrics"]["mae"],
        max_allowable_mae=configuration.get("max_allowable_mae", 35000.0)
    )
    report["stages"]["acceptance_gate"] = gate_res
    
    if not gate_res["acceptance_passed"]:
        report["failure_reason"] = f"Model rejected by acceptance gates: {gate_res['failed_checks']}"
        return report
        
    # Stage 4: Artifact Persistence & Checksumming
    artifact_dest = configuration["artifact_dir"] / f"model_v{configuration['model_version']}.joblib"
    joblib.dump(train_res["fitted_pipeline"], artifact_dest)
    artifact_hash = calculate_sha256(artifact_dest)
    
    report["stages"]["artifact_persistence"] = {
        "saved_path": str(artifact_dest.resolve()),
        "sha256": artifact_hash
    }
    
    report["workflow_status"] = "SUCCESS"
    report["total_duration_seconds"] = round(time.perf_counter() - workflow_start, 3)
    return report

# Execution 1: Normal Valid Run
workflow_config = {
    "feature_columns": FEATURE_CONTRACT,
    "target_column": "price",
    "numeric_features": NUM_COLS,
    "categorical_features": CAT_COLS,
    "allowed_ranges": ALLOWED_RANGES,
    "allowed_categories": ALLOWED_CATEGORIES,
    "model_version": "1.0.0",
    "max_allowable_mae": 35000.0,
    "artifact_dir": ARTIFACT_DIR
}

run_1_report = run_ml_workflow(df_train, df_val, workflow_config)
print("=" * 65)
print(f"AUTOMATED WORKFLOW EXECUTION 1: STATUS -> [{run_1_report['workflow_status']}]")
print("=" * 65)
print(f"  Duration: {run_1_report['total_duration_seconds']}s")
print(f"  Candidate MAE: ${run_1_report['stages']['model_training']['candidate_mae']:,.2f}")
print(f"  Artifact SHA : {run_1_report['stages']['artifact_persistence']['sha256'][:16]}...")

# Execution 2: Deliberately Failing Run (Corrupted Data)
bad_train_data = df_train.copy()
bad_train_data.loc[0:20, "age_years"] = -99.0 # Violates boundary check!
run_2_report = run_ml_workflow(bad_train_data, df_val, workflow_config)
print("\\n" + "=" * 65)
print(f"AUTOMATED WORKFLOW EXECUTION 2: STATUS -> [{run_2_report['workflow_status']}]")
print("=" * 65)
print(f"  Failure Reason: {run_2_report.get('failure_reason')}")
print(f"  Data Gate Passed: {run_2_report['stages']['data_validation']['passed']}")
'''))

    return cells
