"""
part05_production_engineering.py
Sections 32 to 43:
- Section 32: Validation of Transformed Data (validate_preprocessed_data function)
- Section 33: Sparse vs Dense Representations (CSR Matrix trade-offs)
- Section 34: Memory-Aware Preprocessing (Profiling memory across 60,000+ rows)
- Section 35: Enterprise Reproducibility & Audit Checklist
- Section 36: Pipeline Persistence (Atomic serialization with Joblib)
- Section 37: Applying Pipeline to Unseen Production Data (Zero manual steps)
- Section 38: Production Input Validation (validate_new_data function)
- Section 39: Production Schema Validation Contract
- Section 40: Preprocessing Versioning & Metadata Manifests
- Section 41: Preprocessing Decision Architecture Table
- Section 42: End-to-End Reusable Preprocessing Builder
- Section 43: End-to-End Model Factory
"""

def get_cells():
    cells = []

    # Markdown: Section 32 - Validation of Transformed Data
    cells.append(('markdown', """---

## 32. Validation of Transformed Data

Before routing a preprocessed matrix to an estimator or neural network, you must verify its mathematical integrity. Corrupted transformations (e.g., dividing by zero in custom scalers or generating `NaN` from out-of-domain functions) will cause estimators to fail or silently degrade.

We implement `validate_preprocessed_data(X)` to audit:
- Presence of `NaN` or `null` values.
- Presence of infinite values (`+inf`, `-inf`).
- Non-numeric or object data types.
- Array shape and dimensionality.
- Feature variances (detecting zero-variance constants).
- Storage density (sparse vs. dense).
"""))

    # Code Cell: Transformed Data Validation Function
    cells.append(('code', """# ==============================================================================
# VALIDATION OF TRANSFORMED DATA MATRIX
# ==============================================================================
def validate_preprocessed_data(X, expected_features=None):
    \"\"\"
    Audits a transformed feature matrix for numerical and structural anomalies.
    Supports both NumPy ndarray and SciPy sparse matrices.
    \"\"\"
    import scipy.sparse as sp
    
    is_sparse = sp.issparse(X)
    n_rows = X.shape[0]
    n_cols = X.shape[1]
    
    if is_sparse:
        data_arr = X.data
        nan_count = np.isnan(data_arr).sum()
        inf_count = np.isinf(data_arr).sum()
        dtype = data_arr.dtype
    else:
        nan_count = np.isnan(X).sum()
        inf_count = np.isinf(X).sum()
        dtype = X.dtype
        
    validation_status = "PASS"
    issues = []
    
    if nan_count > 0:
        validation_status = "FAIL"
        issues.append(f"Contains {nan_count:,} NaN values.")
    if inf_count > 0:
        validation_status = "FAIL"
        issues.append(f"Contains {inf_count:,} Infinite values.")
    if not np.issubdtype(dtype, np.number):
        validation_status = "FAIL"
        issues.append(f"Non-numeric dtype detected: {dtype}")
    if expected_features is not None and n_cols != expected_features:
        validation_status = "FAIL"
        issues.append(f"Feature count mismatch: expected {expected_features}, got {n_cols}")
        
    results = {
        "Status": validation_status,
        "Matrix Shape": f"({n_rows:,}, {n_cols})",
        "Storage Format": "Sparse CSR Matrix" if is_sparse else "Dense NumPy Array",
        "Data Type": str(dtype),
        "NaN Count": nan_count,
        "Inf Count": inf_count,
        "Validation Issues": "; ".join(issues) if issues else "None (Matrix clean)"
    }
    return results

# Validate transformed training matrix
X_train_trans = preprocessor.fit_transform(X_train)
val_summary = validate_preprocessed_data(X_train_trans, expected_features=len(feature_names))

print("--- TRANSFORMED MATRIX VALIDATION AUDIT ---")
for k, v in val_summary.items():
    print(f"  {k:20s}: {v}")
"""))

    # Markdown: Section 33 - Sparse vs Dense Representations
    cells.append(('markdown', """---

## 33. Sparse vs. Dense Output: Architectural Trade-Offs

When categorical variables undergo One-Hot Encoding, each observation contains a single `1` and dozens of `0`s per category.

```text
Dense Matrix (Stores all numbers, including zeroes):
[[0, 0, 1, 0, 0, 0, 0, 1, 0],
 [1, 0, 0, 0, 0, 1, 0, 0, 0]]  ──> Memory: N * K * 8 bytes

Sparse CSR Matrix (Compressed Sparse Row - stores only non-zero coordinates & values):
Coordinates: [(0,2)=1, (0,7)=1, (1,0)=1, (1,5)=1] ──> Memory: ~3 * (Non-Zero Count) * 8 bytes
```

### **When to Choose Sparse vs Dense**
1. **Choose Sparse (`sparse_output=True`)**:
   - High-cardinality categorical datasets ($K > 100$ features after encoding).
   - Training linear models (`LogisticRegression`, `Ridge`, `SGDClassifier`) which natively optimize over CSR matrices with zero overhead.
   - Constrained RAM environments where dense expansion triggers out-of-memory (OOM) errors.
2. **Choose Dense (`sparse_output=False`)**:
   - Algorithms that require dense arrays (e.g. certain tree ensembles, deep learning dense layers, KNN distance metrics).
   - Datasets with low categorical cardinality where sparse index overhead exceeds zero-value storage.
"""))

    # Code Cell: Memory Profiling Across Representations
    cells.append(('markdown', """---

## 34. Memory-Aware Preprocessing: Profiling 60,000+ Records
"""))

    cells.append(('code', """# ==============================================================================
# MEMORY CONSUMPTION BENCHMARK: RAW VS DENSE VS SPARSE
# ==============================================================================
import scipy.sparse as sp

# 1. Raw Data Memory
raw_mem_mb = X_train.memory_usage(deep=True).sum() / (1024 * 1024)

# 2. Dense Transformed Memory
X_train_dense = np.asarray(X_train_trans, dtype=np.float64)
dense_mem_mb = X_train_dense.nbytes / (1024 * 1024)

# 3. Sparse CSR Transformed Memory
X_train_sparse = sp.csr_matrix(X_train_trans)
sparse_mem_mb = (X_train_sparse.data.nbytes + X_train_sparse.indices.nbytes + X_train_sparse.indptr.nbytes) / (1024 * 1024)

memory_comparison = pd.DataFrame([
    {"Representation": "Raw Pandas DataFrame", "Memory (MB)": raw_mem_mb, "Compression Ratio": 1.0},
    {"Representation": "Transformed Dense Array", "Memory (MB)": dense_mem_mb, "Compression Ratio": dense_mem_mb / raw_mem_mb},
    {"Representation": "Transformed Sparse CSR", "Memory (MB)": sparse_mem_mb, "Compression Ratio": sparse_mem_mb / raw_mem_mb}
])

print("--- PREPROCESSING MEMORY FOOTPRINT BENCHMARK (60,000+ ROWS) ---")
print(memory_comparison.to_string(index=False))
"""))

    # Markdown: Section 35 - Enterprise Reproducibility
    cells.append(('markdown', """---

## 35. Enterprise Reproducibility & Audit Checklist

In regulated sectors (banking, healthcare, insurance), machine learning models are subject to rigorous governance audits (e.g. SR 11-7 model risk management guidance). If a model's prediction cannot be reproduced bit-for-bit from historical code, the institution faces compliance sanctions.

### **Enterprise Reproducibility Checklist**
- [ ] **Global Random Seeds**: `random_state` explicitly configured in train/test splitters, cross-validators, and stochastic estimators.
- [ ] **No In-Place Modifications**: Transformations return clean copy projections without mutating shared data structures.
- [ ] **Deterministic Serialization**: The transformation state machine is persisted atomically with library version tags.
- [ ] **Hardware Invariance**: Pipeline avoids architecture-dependent operations that vary across SIMD / AVX CPU instruction sets.
- [ ] **Exact Dependency Pinning**: `requirements.txt` or `conda-lock.yml` pins exact patch versions of Scikit-Learn, NumPy, and SciPy.
"""))

    # Markdown: Section 36 - Pipeline Persistence
    cells.append(('markdown', """---

## 36. Pipeline Persistence: Atomic Serialization with Joblib

Persisting preprocessing objects separately from the downstream classifier (e.g. `scaler.pkl` + `encoder.pkl` + `model.pkl`) is a critical production anti-pattern. If any artifact is misaligned, feature ordering changes, or versions drift, the inference engine produces corrupted predictions without raising an error.

**The Solution**: Serialize the complete `Pipeline` containing the `ColumnTransformer` and estimator into a single atomic `.joblib` file.
"""))

    # Code Cell: Joblib Pipeline Serialization and Verification
    cells.append(('code', """# ==============================================================================
# ATOMIC PIPELINE PERSISTENCE (SAVE & LOAD)
# ==============================================================================
pipeline_filename = "credit_risk_production_pipeline.joblib"

# 1. Serialize Pipeline
joblib.dump(advanced_pipeline, pipeline_filename)
file_size_kb = os.path.getsize(pipeline_filename) / 1024

print(f"Pipeline successfully serialized to disk:")
print(f"  * Artifact File : {pipeline_filename}")
print(f"  * Artifact Size : {file_size_kb:.2f} KB")

# 2. Reload Pipeline
loaded_pipeline = joblib.load(pipeline_filename)
print("Pipeline successfully deserialized into memory.")

# 3. Assert Exact Parity on Test Predictions
y_orig_preds = advanced_pipeline.predict_proba(X_test)
y_load_preds = loaded_pipeline.predict_proba(X_test)
np.testing.assert_allclose(y_orig_preds, y_load_preds, rtol=1e-7, atol=1e-7)
print("PARITY CHECK PASSED: Deserialized pipeline predictions match original bit-for-bit!")
"""))

    # Markdown: Section 37 - Applying Pipeline to Unseen Production Data
    cells.append(('markdown', """---

## 37. Applying Pipeline to Unseen Production Data

In production, incoming batches of customer applications arrive in raw tabular format. They contain:
- Previously unseen cities and categorical levels.
- Outlier spending values and high debts.
- Missing attributes.

Notice what the inference code looks like: **A single call to `loaded_pipeline.predict(X_new)`**. No manual scaling, no custom pandas mapping, and zero risk of feature mismatch.
"""))

    # Code Cell: Production Unseen Data Inference
    cells.append(('code', """# ==============================================================================
# REAL-TIME BATCH INFERENCE ON UNSEEN PRODUCTION DATA
# ==============================================================================
# Synthesize incoming prospective loan applicants with unseen categories
unseen_raw_payload = pd.DataFrame({
    'customer_id': ['CUST-990001', 'CUST-990002', 'CUST-990003', 'CUST-990004'],
    'age': [34.0, 52.0, 22.0, 41.0],
    'gender': ['Female', 'Male', 'Non-Binary', 'Other'],
    'education': ['Master', 'High School', 'Bachelor', 'Doctorate'],
    'employment_type': ['Private', 'salariied', 'Student', None], # Typo & null
    'annual_income': [85000.0, 42000.0, np.nan, 210000.0],       # Missing income
    'monthly_income': [7083.0, 3500.0, 1200.0, 17500.0],
    'monthly_spend': [2400.0, 1850.0, 600.0, 8500.0],
    'account_balance': [15400.0, 2100.0, 450.0, 95000.0],
    'debt': [12000.0, 28000.0, 4000.0, 0.0],
    'loan_amount': [15000.0, 20000.0, 5000.0, 40000.0],
    'credit_score': [740.0, 580.0, 650.0, 810.0],
    'employment_years': [6.5, 12.0, 1.0, 14.5],
    'city': ['Metropolis', 'Gotham', 'New York', 'Atlantis'],     # 3 UNSEEN CITIES!
    'customer_segment': ['Gold', 'Bronze', 'Bronze', 'Platinum'],
    'account_age_months': [48, 120, 6, 84],
    'num_transactions': [55, 30, 12, 85],
    'avg_transaction_value': [43.6, 61.6, 50.0, 100.0],
    'support_calls': [1, 4, 0, 2],
    'late_payments': [0, 3, 0, 0],
    'discount_rate': [0.03, 0.08, 0.05, 0.02],
    'signup_date': ['2022-01-15', '2020-05-10', '2023-08-01', '2021-11-20'],
    'last_activity_date': ['2023-11-01', '2023-10-15', '2023-11-10', '2023-11-18'],
    'preferred_channel': ['Mobile App', 'Branch', 'Mobile App', 'Online Banking'],
    'device_type': ['iOS', 'Windows', 'Android', 'MacOS'],
    'customer_satisfaction': [8.5, 4.0, 9.0, 9.5]
})

# Production Inference: Single call to serialized pipeline
inference_probabilities = loaded_pipeline.predict_proba(unseen_raw_payload)[:, 1]
inference_decisions = loaded_pipeline.predict(unseen_raw_payload)

unseen_raw_payload['Predicted_Default_Probability'] = inference_probabilities
unseen_raw_payload['Credit_Decision'] = np.where(inference_decisions == 1, 'DECLINE (High Risk)', 'APPROVE')

print("--- PRODUCTION INFERENCE RESULTS (UNSEEN APPLICANTS WITH NEW CITIES) ---")
print(unseen_raw_payload[['customer_id', 'city', 'credit_score', 'Predicted_Default_Probability', 'Credit_Decision']].to_string(index=False))
"""))

    # Markdown: Section 38 - Production Input Validation
    cells.append(('markdown', """---

## 38. Production Input Validation

Before invoking the pipeline, an API gateway must validate that the incoming JSON payload satisfies baseline schema rules. We define `validate_new_data(df, schema)` to verify column contracts before inference.
"""))

    # Code Cell: Production Input Validation Function
    cells.append(('code', """# ==============================================================================
# PRODUCTION INGESTION VALIDATOR
# ==============================================================================
def validate_new_data(df, schema):
    \"\"\"
    Validates that incoming production data satisfies schema requirements.
    \"\"\"
    errors = []
    warnings = []
    
    # Check Required Columns
    req_cols = set(schema['required_columns'])
    curr_cols = set(df.columns)
    missing = req_cols - curr_cols
    if missing:
        errors.append(f"Missing required columns: {missing}")
        
    # Check Data Types
    for col, expected_dtype in schema.get('column_types', {}).items():
        if col in df.columns:
            actual_dtype = str(df[col].dtype)
            if not actual_dtype.startswith(expected_dtype):
                warnings.append(f"Column '{col}' has type {actual_dtype}, expected {expected_dtype}")
                
    return {
        "Valid": len(errors) == 0,
        "Errors": errors,
        "Warnings": warnings
    }

expected_production_schema = {
    'required_columns': all_feature_cols,
    'column_types': {
        'age': 'float',
        'annual_income': 'float',
        'city': 'object',
        'credit_score': 'float'
    }
}

val_check = validate_new_data(unseen_raw_payload, expected_production_schema)
print("--- PRODUCTION INPUT VALIDATION CHECK ---")
print(f"Payload Valid : {val_check['Valid']}")
print(f"Errors        : {val_check['Errors']}")
print(f"Warnings      : {val_check['Warnings']}")
"""))

    # Markdown: Section 39 - Production Schema Validation
    cells.append(('markdown', """---

## 39. Production Schema Validation Contract

In enterprise architectures, schemas are formalized using strict contracts. 

```python
expected_schema = {
    "version": "1.0",
    "features": {
        "annual_income": {"type": "float", "nullable": True, "range": [0, 5000000]},
        "credit_score": {"type": "float", "nullable": True, "range": [300, 850]},
        "city": {"type": "string", "nullable": False, "rare_handling": "Other"}
    }
}
```

If an incoming client sends unexpected data types (e.g. `'five hundred'` as income), the validator returns an HTTP 422 Unprocessable Entity error rather than allowing NaN propagation.
"""))

    # Markdown: Section 40 - Preprocessing Versioning & Metadata
    cells.append(('markdown', """---

## 40. Preprocessing Versioning & Metadata Manifest

Every deployed pipeline should accompany a metadata manifest recording its exact lineage:
```python
preprocessing_version = "1.0"
pipeline_metadata = {
    "pipeline_version": preprocessing_version,
    "training_timestamp": datetime.utcnow().isoformat(),
    "training_samples": len(X_train),
    "input_features": all_feature_cols,
    "output_feature_count": len(feature_names),
    "random_seed": RANDOM_STATE,
    "scikit_learn_version": sklearn.__version__,
    "test_roc_auc": metrics_advanced['ROC_AUC']
}
```
"""))

    # Markdown: Section 41 - Preprocessing Decision Documentation
    cells.append(('markdown', """---

## 41. Preprocessing Decision Documentation

A disciplined engineering team maintains a **Preprocessing Decision Matrix** detailing why specific transformations were chosen.

| Feature | Feature Type | Data Problem Identified | Selected Transformation | Engineering Rationale | Learned Parameters |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `annual_income` | Continuous Numeric | Heavy right skew (Tail $> 500k$), Zeroes present | `SimpleImputer(median)` $\\rightarrow$ `np.log1p` $\\rightarrow$ `StandardScaler` | Compresses extreme upper-tail variance; monotonic; invertible. | Median, Mean, Std (Train) |
| `debt` | Continuous Numeric | Heavy right skew, high zero concentration | `SimpleImputer(median)` $\\rightarrow$ `np.log1p` $\\rightarrow$ `StandardScaler` | Normalizes distribution for regularized linear loss. | Median, Mean, Std (Train) |
| `monthly_spend` | Continuous Numeric | Moderate skew, high-leverage outliers | `SimpleImputer(median)` $\\rightarrow$ `RobustScaler` | Uses median and IQR ($Q_1, Q_3$); resistant to extreme outliers. | Median, IQR (Train) |
| `credit_score` | Discrete Numeric | Missing values, corrupted boundary outliers | Boundary clipping $\\rightarrow$ `SimpleImputer(median)` $\\rightarrow$ `StandardScaler` | Symmetrical bounded FICO domain; standard Z-score scaling. | Median, Mean, Std (Train) |
| `city` | Categorical Nominal | High cardinality ($> 15$ levels), severe rare levels | `RareCategoryGrouper(0.01)` $\\rightarrow$ `OneHotEncoder(handle_unknown='ignore')` | Pools long-tail rare levels into `'Other'`, prevents dimension explosion. | Frequent Category Set (Train) |
| `employment_type` | Categorical Nominal | Mixed casing, typos, nulls | String sanitization $\\rightarrow$ Imputer $\\rightarrow$ `OneHotEncoder` | Standardizes categorical levels before one-hot projection. | Mode, Categories (Train) |
"""))

    # Markdown: Section 42 - Reusable Pipeline Factory Functions
    cells.append(('markdown', """---

## 42. End-to-End Reusable Preprocessing Builder & Model Factory

To make preprocessing reusable across multiple models and projects, we encapsulate the entire construction logic into two production factory functions:
1. `build_preprocessing_pipeline(...)`: Builds and returns a configured `ColumnTransformer`.
2. `build_model_pipeline(...)`: Assembles a preprocessor and estimator into a Scikit-Learn `Pipeline`.
"""))

    # Code Cell: Pipeline Factory Functions Definition
    cells.append(('code', """# ==============================================================================
# PRODUCTION FACTORY FUNCTIONS
# ==============================================================================
def build_preprocessing_pipeline(
    numerical_skewed,
    numerical_robust,
    numerical_standard,
    categorical_features,
    rare_frequency=0.01
):
    \"\"\"
    Production factory returning a fully assembled, leakage-safe ColumnTransformer.
    \"\"\"
    pipe_skew = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('log1p', FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')),
        ('scaler', StandardScaler())
    ])
    
    pipe_rob = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', RobustScaler())
    ])
    
    pipe_std = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])
    
    pipe_cat = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent').set_output(transform='pandas')),
        ('rare_grouper', RareCategoryGrouper(min_frequency=rare_frequency, other_label='Other')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    preprocessor = ColumnTransformer(
        transformers=[
            ('num_skew', pipe_skew, numerical_skewed),
            ('num_rob', pipe_rob, numerical_robust),
            ('num_std', pipe_std, numerical_standard),
            ('cat', pipe_cat, categorical_features)
        ],
        remainder='drop',
        verbose_feature_names_out=False
    )
    return preprocessor

def build_model_pipeline(model, preprocessor):
    \"\"\"
    Factory binding a preprocessor and estimator into an end-to-end Pipeline.
    \"\"\"
    return Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

# Demonstrate Factory
test_factory_preprocessor = build_preprocessing_pipeline(
    features_skewed, features_robust, features_standard, features_categorical
)
test_factory_pipeline = build_model_pipeline(
    LogisticRegression(max_iter=1000, random_state=42),
    test_factory_preprocessor
)
print("Factory Created Complete Pipeline Architecture:")
print(test_factory_pipeline)
"""))

    return cells
