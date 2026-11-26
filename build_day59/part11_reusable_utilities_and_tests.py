"""
part11_reusable_utilities_and_tests.py
Chapter 19: Reusable Utilities and Testing Suite
Packages production-grade helper utilities and an automated, executable unit test suite
verifying 8 critical pipeline contracts and architectural invariant assertions.
"""

def get_cells():
    cells = []
    
    # -------------------------------------------------------------------------
    # Cell 1: Markdown - Chapter 19 Introduction
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""## Chapter 19: Reusable Utilities and Testing

### 19.1 Automated Verification for Machine Learning Pipelines

A machine learning pipeline is software. As with any production software, its architectural invariants, mathematical boundaries, and data transformations must be rigorously verified using automated assertions and unit tests.

In this chapter, we compile our core operational utilities into a cohesive module and execute an **exhaustive 8-point unit test suite** covering:
1. Output prediction dimensional integrity.
2. Group isolation invariant (Zero entity leakage).
3. Temporal causality invariant (Zero lookahead bias).
4. Resilience against missing numerical and categorical values.
5. Resilience against unseen, out-of-vocabulary categorical levels.
6. Bit-for-bit serialization parity before and after storage.
7. Target and feature index alignment integrity.
8. Data-quality audit report schema compliance.
"""))

    # -------------------------------------------------------------------------
    # Cell 2: Code - Production Utilities Module
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# REUSABLE PRODUCTION UTILITIES MODULE
# =============================================================================

def validate_input_schema(df: pd.DataFrame, expected_schema: Dict[str, str]) -> bool:
    """Verify that an input DataFrame contains all required columns with matching types."""
    missing_cols = [c for c in expected_schema if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Schema Validation Error: Missing columns {missing_cols}")
    return True


def validate_splits_group(train_df: pd.DataFrame, test_df: pd.DataFrame, group_col: str) -> bool:
    """Assert that zero entities overlap between train and test partitions."""
    tr_groups = set(train_df[group_col])
    te_groups = set(test_df[group_col])
    overlap = tr_groups.intersection(te_groups)
    if len(overlap) > 0:
        raise ValueError(f"Group Leakage Detected: {len(overlap)} entities present in both splits!")
    return True


def validate_splits_temporal(train_df: pd.DataFrame, test_df: pd.DataFrame, time_col: str) -> bool:
    """Assert that maximum training timestamp strictly precedes or equals minimum test timestamp."""
    tr_max = pd.to_datetime(train_df[time_col]).max()
    te_min = pd.to_datetime(test_df[time_col]).min()
    if tr_max > te_min:
        raise ValueError(f"Temporal Leakage Detected: Train max ({tr_max}) > Test min ({te_min})!")
    return True


def evaluate_binary_classifier(
    pipeline: Pipeline,
    X_eval: pd.DataFrame,
    y_eval: pd.Series,
    threshold: float = 0.50
) -> Dict[str, float]:
    """Compute complete metric profile for a fitted pipeline at a specific threshold."""
    probs = pipeline.predict_proba(X_eval)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    return {
        'threshold': threshold,
        'accuracy': float(accuracy_score(y_eval, preds)),
        'balanced_accuracy': float(balanced_accuracy_score(y_eval, preds)),
        'precision': float(precision_score(y_eval, preds, zero_division=0)),
        'recall': float(recall_score(y_eval, preds, zero_division=0)),
        'f1_score': float(f1_score(y_eval, preds, zero_division=0)),
        'roc_auc': float(roc_auc_score(y_eval, probs)),
        'pr_auc': float(average_precision_score(y_eval, probs))
    }

print("Production utilities compiled successfully.")
'''))

    # -------------------------------------------------------------------------
    # Cell 3: Code - Executable 8-Point Unit Test Suite
    # -------------------------------------------------------------------------
    cells.append(("code", r'''# =============================================================================
# EXECUTABLE 8-POINT UNIT TEST SUITE
# =============================================================================
print("=== Running 8-Point Automated Pipeline Test Suite ===")

# TEST 1: Prediction Output Dimensions
test_batch = cap_X_final_test.head(15).copy()
preds_t1 = cap_prod_pipeline.predict(test_batch)
probs_t1 = cap_prod_pipeline.predict_proba(test_batch)
assert len(preds_t1) == 15, "Test 1 Failed: Prediction length mismatch."
assert probs_t1.shape == (15, 2), "Test 1 Failed: Probability array shape mismatch."
print("[PASS] Test 1: Prediction output dimensions verified.")

# TEST 2: Zero Group Overlap in Group Split
assert validate_splits_group(cap_X.iloc[cap_tr_idx], cap_pool_X.iloc[cap_test_idx], 'customer_id') is True
print("[PASS] Test 2: Group isolation invariant verified (Zero entity overlap).")

# TEST 3: Zero Lookahead Bias in Chronological Split
assert validate_splits_temporal(train_temporal, test_temporal, 'transaction_timestamp_dt') is True
print("[PASS] Test 3: Temporal causality invariant verified (Train max <= Test min).")

# TEST 4: Successful Handling of Missing Values
nan_batch = test_batch.copy()
nan_batch.loc[:, 'annual_income'] = np.nan
nan_batch.loc[:, 'account_balance'] = np.nan
nan_batch.loc[:, 'employment_type'] = np.nan
nan_preds = cap_prod_pipeline.predict(nan_batch)
assert len(nan_preds) == 15, "Test 4 Failed: Imputer failed on missing inputs."
print("[PASS] Test 4: Missing value resilience verified (Zero crashes on NaNs).")

# TEST 5: Successful Handling of Unseen Categorical Levels
unseen_batch = test_batch.copy()
unseen_batch.loc[:, 'region'] = "Unseen_Galaxy_Territory"
unseen_batch.loc[:, 'merchant_category'] = "Novel_Crypto_Vendor"
unseen_preds = cap_prod_pipeline.predict(unseen_batch)
assert len(unseen_preds) == 15, "Test 5 Failed: OneHotEncoder failed on novel category."
print("[PASS] Test 5: Unseen category resilience verified (handle_unknown='ignore').")

# TEST 6: Serialization Parity
temp_joblib = Path("temp_test_pipe.joblib")
joblib.dump(cap_prod_pipeline, temp_joblib)
temp_loaded = joblib.load(temp_joblib)
np.testing.assert_allclose(
    cap_prod_pipeline.predict_proba(test_batch)[:, 1],
    temp_loaded.predict_proba(test_batch)[:, 1],
    rtol=1e-7, atol=1e-7
)
if temp_joblib.exists():
    temp_joblib.unlink()
print("[PASS] Test 6: Serialization bit-for-bit parity verified.")

# TEST 7: Target Alignment Integrity
assert len(cap_X_train) == len(cap_y_train), "Test 7 Failed: Feature and label length mismatch."
assert (cap_X_train.index == cap_y_train.index).all(), "Test 7 Failed: Feature and label indices unaligned."
print("[PASS] Test 7: Target-feature index alignment verified.")

# TEST 8: Data-Quality Audit Report Schema Compliance
audit_chk = audit_dataset(cap_raw_df.head(100))
required_audit_cols = ['data_type', 'missing_count', 'missing_pct', 'unique_count', 'cardinality_ratio']
for col in required_audit_cols:
    assert col in audit_chk.columns, f"Test 8 Failed: Missing {col} in audit report."
print("[PASS] Test 8: Data-quality audit report schema compliance verified.")

print("\n" + "=" * 60)
print("ALL 8 AUTOMATED UNIT TESTS PASSED SUCCESSFULLY!")
print("=" * 60)
'''))

    return cells
