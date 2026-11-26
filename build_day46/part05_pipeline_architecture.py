"""
part05_pipeline_architecture.py - Sections 39 to 56
Preprocessing Order, The Golden Rule, Wrong vs. Correct Workflow, Why Manual Does Not Scale,
Pipeline, Categorical Pipeline, ColumnTransformer, Complete Preprocessor, Model Pipeline,
Fitting & Predicting, Pipeline Visualization, Feature Names Out, Sparse vs Dense,
Memory Considerations, Validation Suite & Sanity Checks, Data Leakage Checklist.
"""

def get_cells():
    cells = []

    # Section 39: Preprocessing Order
    cells.append(('markdown', """## 39. The Mathematics of Preprocessing Order

A frequent dilemma faced by data science practitioners is deciding the exact sequence of transformations.

```text
               THE CANONICAL PREPROCESSING SEQUENCE
               
     [ STEP 1: PARTITION DATA (TRAIN / VAL / TEST) ]
             │ (Seals the holdout sets forever)
             ▼
     [ STEP 2: PARSE & EXTRACT TEMPORAL ATTRIBUTES ]
             │ (Generates calendar numbers from dates)
             ▼
     [ STEP 3: IMPUTE MISSING VALUES ]
             │ (Fills NaNs so scalers/encoders have complete data)
             ▼
     [ STEP 4: CATEGORICAL ENCODING ]
             │ (Converts string categories to numeric matrices)
             ▼
     [ STEP 5: SKEWNESS POWER TRANSFORMATION ]
             │ (Stabilizes variance on strictly positive/raw values)
             ▼
     [ STEP 6: NUMERICAL SCALING ]
             │ (Standardizes/bounds continuous columns)
             ▼
     [ STEP 7: VALIDATION & ESTIMATOR TRAINING ]
```

### Why Ordering Matters:
1. **Partitioning MUST Precede Imputation**: If you impute before splitting, the test set's mean/median contaminates the training set imputation.
2. **Imputation MUST Precede Scaling**: Most scaling algorithms (`StandardScaler`, `MinMaxScaler`) cannot perform calculations on `np.nan` values. Missing entries must be resolved first.
3. **Power Transforms SHOULD Precede Scaling**: `PowerTransformer` and `log1p` operate on original units. Applying them after standardizing to negative z-scores violates domain constraints (e.g., Box-Cox requires strictly positive numbers).
"""))

    # Section 40: The Golden Rule
    cells.append(('markdown', """## 40. The Golden Rule of Data Preprocessing

<div style="background-color: #ffebee; border-left: 8px solid #c62828; padding: 20px; border-radius: 4px; margin: 20px 0;">
    <h2 style="color: #c62828; margin-top: 0; font-weight: 800; letter-spacing: 1px;">
        THE GOLDEN RULE OF PREPROCESSING:
    </h2>
    <h3 style="color: #b71c1c; font-weight: 700; margin-bottom: 10px;">
        NEVER LEARN PREPROCESSING PARAMETERS FROM TEST OR VALIDATION DATA.
    </h3>
    <p style="font-size: 15px; line-height: 1.6; color: #212121; margin: 0;">
        <b>TRAINING PARTITION:</b> Fit preprocessing estimators (compute &mu;, &sigma;, medians, category dictionaries) and transform the training split.<br>
        <b>VALIDATION & TEST PARTITIONS:</b> Strictly call <code>.transform()</code> using the frozen parameters learned from the training split. Never call <code>.fit()</code> or <code>.fit_transform()</code> on holdout records!
    </p>
</div>
"""))

    # Section 41: Wrong Preprocessing Workflow
    cells.append(('markdown', """## 41. The Catastrophic (Wrong) Workflow in Code

Let us demonstrate how a beginner mistakenly writes preprocessing code:
"""))

    # Code cell: Wrong workflow demo
    cells.append(('code', """# --- THE WRONG (DISASTROUS) WORKFLOW ---
# 1. Global imputation across the entire dataset
flawed_imputer = SimpleImputer(strategy='median')
df_numeric_leaked = flawed_imputer.fit_transform(df_master[NUMERICAL_COLS]) # LEAK!

# 2. Global scaling across the entire dataset
flawed_scaler = StandardScaler()
df_scaled_leaked = flawed_scaler.fit_transform(df_numeric_leaked)            # LEAK!

# 3. Global encoding across the entire dataset
flawed_encoder = OneHotEncoder(sparse_output=False)
df_encoded_leaked = flawed_encoder.fit_transform(df_master[NOMINAL_CATEGORICAL_COLS]) # LEAK!

# 4. Splitting after data is already completely contaminated
X_leaked = np.hstack([df_scaled_leaked, df_encoded_leaked])
X_tr_leak, X_te_leak, y_tr_leak, y_te_leak = train_test_split(
    X_leaked, df_master['target_default'], test_size=0.20, random_state=42
)

print("[FAILED ARCHITECTURE] Global fitting executed before splitting!")
print(f"Total contaminated feature dimensions: {X_leaked.shape[1]}")
print("Why this fails: The test set's mean, variance, and categories are already embedded")
print("                into every single row of the training partition.")
"""))

    # Section 42: Correct Preprocessing Workflow
    cells.append(('markdown', """## 42. The Correct (Manual) Workflow in Code

Now, let us examine the proper separation:
1. Split first.
2. Fit transformers exclusively on `X_train`.
3. Transform `X_train` and `X_test` with the fitted objects.
"""))

    # Code cell: Correct manual workflow
    cells.append(('code', """# --- THE CORRECT MANUAL WORKFLOW ---
# 1. Partition raw features FIRST
X_train_clean, X_test_clean, y_train_clean, y_test_clean = train_test_split(
    X_raw, y_raw, test_size=0.20, random_state=RANDOM_STATE, stratify=y_raw
)

# 2. Numerical Imputation: Fit ONLY on training split
clean_num_imputer = SimpleImputer(strategy='median')
clean_num_imputer.fit(X_train_clean[NUMERICAL_COLS]) # Fit on train only!

X_tr_num_imp = clean_num_imputer.transform(X_train_clean[NUMERICAL_COLS])
X_te_num_imp = clean_num_imputer.transform(X_test_clean[NUMERICAL_COLS])

# 3. Numerical Scaling: Fit ONLY on training imputed data
clean_scaler = StandardScaler()
clean_scaler.fit(X_tr_num_imp) # Fit on train only!

X_tr_num_scaled = clean_scaler.transform(X_tr_num_imp)
X_te_num_scaled = clean_scaler.transform(X_te_num_imp)

# 4. Categorical Imputation & Encoding: Fit ONLY on training split
clean_cat_imputer = SimpleImputer(strategy='most_frequent')
clean_cat_imputer.fit(X_train_clean[NOMINAL_CATEGORICAL_COLS])

X_tr_cat_imp = clean_cat_imputer.transform(X_train_clean[NOMINAL_CATEGORICAL_COLS])
X_te_cat_imp = clean_cat_imputer.transform(X_test_clean[NOMINAL_CATEGORICAL_COLS])

clean_encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
clean_encoder.fit(X_tr_cat_imp)

X_tr_cat_enc = clean_encoder.transform(X_tr_cat_imp)
X_te_cat_enc = clean_encoder.transform(X_te_cat_imp)

# 5. Assemble final matrices
X_train_proc_manual = np.hstack([X_tr_num_scaled, X_tr_cat_enc])
X_test_proc_manual  = np.hstack([X_te_num_scaled,  X_te_cat_enc])

print("CORRECT MANUAL WORKFLOW VERIFICATION:")
print(f"  * X_train processed shape : {X_train_proc_manual.shape}")
print(f"  * X_test processed shape  : {X_test_proc_manual.shape}")
print(f"  * Verification: Test set was NEVER passed to any .fit() method!")
"""))

    # Section 43: Why Manual Preprocessing Does Not Scale
    cells.append(('markdown', """## 43. Why Manual Preprocessing Does Not Scale

Notice how cumbersome and fragile Section 42's code was:
1. **Extreme Boilerplate & Fragility**: We had to maintain separate objects (`clean_num_imputer`, `clean_scaler`, `clean_cat_imputer`, `clean_encoder`), manually tracking array slices and concatenations.
2. **High Human Error Probability**: A single copy-paste typo (e.g., calling `clean_scaler.fit(X_te_num_imp)`) introduces silent leakage that produces no runtime errors.
3. **Impossible Deployment Overhead**: When deploying a model to a REST API microservice, you must serialize 6 different Python objects and reconstruct the exact order of manual transformations on incoming JSON payloads.
4. **Cross-Validation Leakage**: If you perform 5-fold cross-validation, you must manually rewrite the entire pipeline 5 separate times inside a Python `for` loop.

### The Professional Engineering Solution:
**Scikit-Learn Pipelines & ColumnTransformers.**
"""))

    # Section 44: Scikit-Learn Pipeline
    cells.append(('markdown', """## 44. The Scikit-Learn `Pipeline`

A `Pipeline` sequentially chains multiple transformer steps followed by an optional final estimator.

```python
from sklearn.pipeline import Pipeline

numerical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
```

### How `Pipeline` Prevents Leakage Automatically:
* When you call `pipeline.fit(X_train)`, it calls `.fit_transform()` on Step 1, passes the result to Step 2, and fits Step 2.
* When you call `pipeline.transform(X_test)`, it calls `.transform()` on Step 1, passes the output to Step 2, and calls `.transform()` on Step 2.
* **Leakage is mathematically impossible** because test samples never touch `.fit()`.
"""))

    # Section 45: Categorical Pipeline
    cells.append(('markdown', """## 45. The Categorical Pipeline

Similarly, categorical features require a chain of:
1. Handling missing strings (replacing NaNs with `'Missing'` or the mode).
2. One-hot encoding the cleaned text.

```python
categorical_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])
```
"""))

    # Section 46: ColumnTransformer
    cells.append(('markdown', """## 46. Routing Heterogeneous Data with `ColumnTransformer`

Real-world datasets contain mixed types. You cannot send string cities into `StandardScaler`, and you cannot send float incomes into `OneHotEncoder`.

`sklearn.compose.ColumnTransformer` acts as a multi-track rail switchboard:

```text
                               INPUT DATAFRAME (df)
                                        │
           ┌────────────────────────────┼────────────────────────────┐
           ▼                            ▼                            ▼
  [NUMERICAL COLUMNS]          [NOMINAL CATEGORIES]          [BINARY COLUMNS]
           │                            │                            │
           ▼                            ▼                            ▼
  [numeric_pipeline]          [categorical_pipeline]          [passthrough]
    SimpleImputer                SimpleImputer                 Remain 0/1
    StandardScaler               OneHotEncoder                 Untouched
           │                            │                            │
           └────────────────────────────┼────────────────────────────┘
                                        │
                                        ▼
                   [CONCATENATED MODEL-READY NUMPY MATRIX]
```
"""))

    # Section 47: Complete Preprocessor
    cells.append(('markdown', """## 47. Building the Complete Preprocessor

Let us construct our modular enterprise preprocessor:
"""))

    # Code cell: Complete Preprocessor
    cells.append(('code', """# Building Modular Pipelines and Unified ColumnTransformer
num_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('encoder', OneHotEncoder(sparse_output=False, handle_unknown='ignore'))
])

ord_pipeline = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(categories=[['High School', 'Bachelor', 'Master', 'PhD']]))
])

# Combine all branches into a single ColumnTransformer
master_preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, NUMERICAL_COLS),
        ('cat', cat_pipeline, NOMINAL_CATEGORICAL_COLS),
        ('ord', ord_pipeline, ORDINAL_CATEGORICAL_COLS),
        ('bin', 'passthrough', BINARY_COLS)
    ],
    remainder='drop' # Explicitly drops identifier (customer_id) and raw datetime strings
)

print("Master Preprocessor Configured Successfully:")
print(master_preprocessor)
"""))

    # Section 48: Complete Model Pipeline
    cells.append(('markdown', """## 48. The Unified Model Pipeline: Preprocessing + Estimator

The apex of machine learning engineering is bundling the entire preprocessing graph and the predictive model into a single unified `Pipeline` object:

```python
full_model_pipeline = Pipeline(steps=[
    ('preprocessor', master_preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
```

### Why Preprocessor + Model Belong in One Pipeline:
1. **Single Artifact Serialization**: You serialize (`joblib.dump(full_model_pipeline, 'model.joblib')`) one single file containing all imputation medians, scaler parameters, categorical vocabularies, and logistic regression weights.
2. **Single Method Call Inference**: An incoming HTTP payload with raw strings and missing values is scored by simply executing:
   `full_model_pipeline.predict_proba(raw_api_dataframe)`
3. **Flawless Hyperparameter Optimization**: `GridSearchCV` can simultaneously search over preprocessing hyperparameters (e.g., `preprocessor__num__imputer__strategy=['mean', 'median']`) and model hyperparameters (`classifier__C=[0.1, 1.0, 10.0]`) with zero leakage across cross-validation folds.
"""))

    # Section 49: Fitting the Complete Pipeline
    cells.append(('markdown', """## 49. Fitting and Predicting with the Unified Pipeline

Let us fit the complete pipeline on our partitioned training data and generate predictions on holdout test records:
"""))

    # Code cell: Fitting full pipeline
    cells.append(('code', """# Fitting Unified End-to-End Model Pipeline
full_model_pipeline = Pipeline(steps=[
    ('preprocessor', master_preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

# Fit on training split
full_model_pipeline.fit(X_train_clean, y_train_clean)

# Generate predictions and probabilities on test split
test_predictions = full_model_pipeline.predict(X_test_clean)
test_probabilities = full_model_pipeline.predict_proba(X_test_clean)[:, 1]

print("END-TO-END PIPELINE EXECUTION SUCCESSFUL:")
print(f"  * Test Records Evaluated : {len(test_predictions):,d}")
print(f"  * Predicted Defaults     : {test_predictions.sum():,d} ({test_predictions.mean():.2%})")
print(f"  * Sample Predicted Probs : {test_probabilities[:5].round(4).tolist()}")
"""))

    # Section 50: Pipeline Visualization
    cells.append(('markdown', """## 50. Pipeline Architecture Visualization

Scikit-learn provides interactive architectural visualization for inspecting pipeline DAGs. In notebook environments, executing `set_config(display="diagram")` renders the pipeline graph directly:
"""))

    # Code cell: Pipeline visual display
    cells.append(('code', """# Displaying the Interactive Pipeline Architecture Graph
from sklearn import set_config
set_config(display="diagram")
full_model_pipeline
"""))

    # Section 51: Transformed Feature Names
    cells.append(('markdown', """## 51. Transformed Feature Names: `get_feature_names_out()`

Historically, feeding data through scikit-learn transformers discarded all column labels, returning an anonymous NumPy array.

In modern scikit-learn, calling `get_feature_names_out()` on a fitted `ColumnTransformer` recovers the exact human-readable feature name for every transformed column:
"""))

    # Code cell: Feature names demo
    cells.append(('code', """# Recovering Post-Transformation Feature Names
# Access the fitted ColumnTransformer step inside the pipeline
fitted_preprocessor = full_model_pipeline.named_steps['preprocessor']
feature_names = fitted_preprocessor.get_feature_names_out()

print(f"Total Transformed Features Generated: {len(feature_names)}")
print("\\nFirst 15 Generated Feature Names:")
for idx, name in enumerate(feature_names[:15], 1):
    print(f"  {idx:2d}. {name}")
"""))

    # Section 52: Sparse vs Dense Output
    cells.append(('markdown', """## 52. Sparse vs. Dense Output Matrices

When one-hot encoding categorical variables with many levels, $95\\%$ to $99\\%$ of elements in the resulting matrix are zero.

```text
                  SPARSE VS. DENSE MATRIX TRADE-OFF
                  
     [DENSE NUMPY ARRAY]                      [SCIPY CSR SPARSE MATRIX]
 Stores every single element in RAM.     Stores only non-zero coordinates:
 [1.0, 0.0, 0.0, 0.0, 0.0]               (row_idx, col_idx, value).
 Memory: N x P x 8 bytes.                Memory: O(non_zeros) bytes.
                                         
 When to Use Dense:                      When to Use Sparse:
 • Small to moderate features (< 200).   • Huge vocabularies (NLP, 10,000+ words).
 • Tree ensembles requiring dense.       • Thousands of one-hot encoded categories.
 • Fast vectorized debugging.            • High-cardinality e-commerce transaction logs.
```
"""))

    # Section 53: Memory Considerations
    cells.append(('markdown', """## 53. Memory Optimization in Enterprise Preprocessing

Consider the memory footprint of one-hot encoding a high-cardinality column:
* $1,000,000$ rows $\\times 5,000$ unique categories.
* Dense 64-bit float representation:
  $$\\text{RAM} = 1,000,000 \\times 5,000 \\times 8 \\text{ bytes} = 40,000,000,000 \\text{ bytes} \\approx 40 \\text{ GB!}$$
  *Result: Out-Of-Memory (OOM) Kernel Crash.*
* SciPy CSR Sparse representation:
  $$\\text{RAM} = 1,000,000 \\text{ non-zeros} \\times 16 \\text{ bytes} \\approx 16 \\text{ MB!}$$
"""))

    # Section 54: Preprocessing Validation
    cells.append(('markdown', """## 54. Preprocessing Output Validation

Before allowing any transformed matrix to reach model training, you must validate 5 critical criteria:
1. **Dimensional Consistency**: Training and test matrices must have identical column counts ($P_{\\text{train}} == P_{\\text{test}}$).
2. **Zero Null Tolerance**: Every NaN must be resolved ($0$ missing values).
3. **Finite Values**: No $\\pm \\infty$ values produced by division-by-zero or extreme exponentiation.
4. **Data Type Uniformity**: Output matrix must be purely numeric (`float64` or `float32`).
5. **Observation Count Alignment**: Number of rows must exactly match the labels ($N_X == N_y$).
"""))

    # Section 55: Preprocessing Sanity Checks
    cells.append(('markdown', """## 55. Preprocessing Sanity Checks: Automated Validation Suite

Let us construct a production-ready sanity check utility: `validate_preprocessed_data()`.
"""))

    # Code cell: Preprocessing Validation Suite
    cells.append(('code', """# Automated Preprocessing Validation & Sanity Check Suite
def validate_preprocessed_data(X_train_proc, X_test_proc, y_train, y_test, feature_names=None):
    \"\"\"
    Conducts an exhaustive pre-flight integrity audit on preprocessed feature matrices.
    Raises AssertionError if any critical assumption is violated.
    \"\"\"
    print("=" * 75)
    print("RUNNING AUTOMATED PREPROCESSING INTEGRITY & SANITY CHECKS")
    print("=" * 75)
    
    # 1. Dimension checks
    assert X_train_proc.shape[0] == len(y_train), f"Train rows mismatch: {X_train_proc.shape[0]} vs {len(y_train)}"
    assert X_test_proc.shape[0] == len(y_test), f"Test rows mismatch: {X_test_proc.shape[0]} vs {len(y_test)}"
    assert X_train_proc.shape[1] == X_test_proc.shape[1], (
        f"Feature dimension mismatch! Train has {X_train_proc.shape[1]}, Test has {X_test_proc.shape[1]}"
    )
    print(f"  [PASS] Dimensionality verified: {X_train_proc.shape[1]} features across Train and Test.")
    
    # 2. Null checks
    if hasattr(X_train_proc, 'toarray'): # Sparse handling
        train_nans = np.isnan(X_train_proc.data).sum()
        test_nans = np.isnan(X_test_proc.data).sum()
    else:
        train_nans = np.isnan(X_train_proc).sum()
        test_nans = np.isnan(X_test_proc).sum()
        
    assert train_nans == 0, f"Critical: Found {train_nans} NaNs in preprocessed X_train!"
    assert test_nans == 0, f"Critical: Found {test_nans} NaNs in preprocessed X_test!"
    print("  [PASS] Zero-Null Integrity verified: 0 missing values detected.")
    
    # 3. Finite value checks
    if not hasattr(X_train_proc, 'toarray'):
        assert np.isfinite(X_train_proc).all(), "Critical: Non-finite (inf / -inf) values found in X_train!"
        assert np.isfinite(X_test_proc).all(), "Critical: Non-finite (inf / -inf) values found in X_test!"
        print("  [PASS] Finite Value Integrity verified: No infinite values detected.")
        
    # 4. Feature name count verification
    if feature_names is not None:
        assert len(feature_names) == X_train_proc.shape[1], (
            f"Feature names count ({len(feature_names)}) != feature matrix width ({X_train_proc.shape[1]})"
        )
        print(f"  [PASS] Feature Name Alignment verified: {len(feature_names)} labels mapped.")
        
    print("-" * 75)
    print("ALL PRE-FLIGHT SANITY CHECKS PASSED: DATASET IS 100% MODEL-READY!")
    print("=" * 75)
    return True

# Execute checks on our manual processed arrays
validate_preprocessed_data(
    X_train_proc_manual, X_test_proc_manual, 
    y_train_clean, y_test_clean
)
"""))

    # Section 56: Data Leakage Detection Checklist
    cells.append(('markdown', """## 56. The Comprehensive Data Leakage Detection Checklist

Before releasing any preprocessing codebase or training models, audit your implementation against this non-negotiable checklist:

```text
[✓] TARGET VARIABLE ISOLATION
    [ ] Target y was separated from X BEFORE any transformations were declared or fitted.
    [ ] No post-event variables (e.g. debt collections, bankruptcy filing dates) are present in X.

[✓] PARTITIONING BOUNDARY WALLS
    [ ] train_test_split() was executed BEFORE calling .fit() on any imputer, scaler, or encoder.
    [ ] In cross-validation, preprocessing is fitted exclusively inside each training fold (via Pipeline).

[✓] PARAMETER PURITY
    [ ] Imputation medians/means were computed solely from X_train.
    [ ] Scaling means, standard deviations, min/max values were computed solely from X_train.
    [ ] Categorical vocabularies were learned strictly from X_train.
    [ ] Test and validation partitions are processed strictly via .transform().

[✓] TEMPORAL INTEGRITY
    [ ] If observations are time-stamped, splitting is temporal (Train on past, Test on future).
    [ ] No rolling averages or lag features compute statistics into the future.

[✓] ENTITY INTEGRITY
    [ ] If individual entities have multiple records, GroupShuffleSplit or GroupKFold was utilized.
    [ ] Entity identifier strings (IDs) are excluded from model training features.

[✓] PRODUCTION RESILIENCE
    [ ] OneHotEncoder specifies handle_unknown='ignore'.
    [ ] Transformers, column names, and estimator are bundled into a single deployable Pipeline artifact.
```
"""))

    return cells
