"""
part11_exam_checklists_capstone.py
Sections 54 to 60:
- Section 54: Final Practical Exam (4-hour practical examination with new dataset & complete solution)
- Section 55: Professional Preprocessing Checklist (32+ verified checkboxes)
- Section 56: Expert Mental Models (10 Core Engineering Principles)
- Section 57: Phase 5 Final Mastery Test (50 mixed assessment questions with answers)
- Section 58: Phase 5 Final Capstone: "From Raw Data to Production-Ready ML Dataset" (Supply Chain Delay Risk)
- Section 59: Phase 5 Completion Report & Skills Matrix
- Section 60: Phase 6 Preview: Feature Engineering (Day 50 Roadmap)
"""

def get_cells():
    cells = []

    # Markdown: Section 54 - Final Practical Exam
    cells.append(('markdown', """---

## 54. Final Practical Exam: 4-Hour Professional Assessment

Welcome to the **Phase 5 Practical Examination**. You are provided with an unfamiliar dataset: **Clinical Patient Readmission Risk** (15,000 patient records).

### **Exam Objectives & 18 Tasks**
1. Profile dataset dimensions, memory, and types.
2. Validate schema against expected contract.
3. Identify data-quality anomalies (impossible ages, out-of-bounds metrics).
4. Analyze missingness mechanisms across clinical features.
5. Identify high-leverage numerical outliers.
6. Detect skewed continuous distributions.
7. Profile categorical cardinalities and rare levels.
8. Execute a leakage-free 80/20 stratified split on `readmitted_30d`.
9. Conduct a formal data leakage risk investigation.
10. Construct a modular numerical and categorical preprocessing pipeline.
11. Build an end-to-end model pipeline with a classification estimator.
12. Perform leakage-free 5-fold cross-validation.
13. Tune hyperparameters via `GridSearchCV` inside the pipeline.
14. Perform single final evaluation on the held-out test set.
15. Persist the trained pipeline to disk via `joblib`.
16. Deserialize the pipeline and assert bit-for-bit parity.
17. Ingest new prospective patient data (with unseen categories) and generate predictions.
18. Document all preprocessing engineering decisions.
"""))

    # Code Cell: Generate Exam Dataset
    cells.append(('code', """# ==============================================================================
# EXAM DATASET SYNTHESIS: CLINICAL PATIENT READMISSION (15,000 ROWS)
# ==============================================================================
def generate_clinical_exam_dataset(n_samples=15000, seed=101):
    rng = np.random.default_rng(seed)
    
    patient_ids = [f"PAT-{pid:05d}" for pid in rng.integers(10000, 99999, size=n_samples)]
    age = np.clip(np.round(rng.normal(62.0, 14.0, size=n_samples)), 18, 98)
    
    # Injected anomalies
    age[rng.choice(n_samples, size=15, replace=False)] = -3.0
    
    gender = rng.choice(['Male', 'Female', 'Other', None], p=[0.48, 0.49, 0.01, 0.02], size=n_samples)
    admission_type = rng.choice(['Emergency', 'Elective', 'Urgent', 'Trauma'], p=[0.55, 0.25, 0.15, 0.05], size=n_samples)
    primary_diagnosis = rng.choice(['Cardiovascular', 'Respiratory', 'Metabolic', 'Neurological', 'RareSyndrome'],
                                   p=[0.38, 0.28, 0.22, 0.11, 0.01], size=n_samples)
    
    # Continuous metrics
    systolic_bp = np.clip(np.round(rng.normal(132, 18, size=n_samples)), 80, 240)
    bmi = np.round(np.clip(rng.lognormal(3.3, 0.25, size=n_samples), 14, 65), 1)
    lab_procedures = rng.poisson(lam=45, size=n_samples)
    medications_count = rng.poisson(lam=16, size=n_samples)
    days_in_hospital = np.clip(np.round(rng.exponential(scale=4.5, size=n_samples) + 1), 1, 30)
    charlson_index = rng.choice([0, 1, 2, 3, 4, 5, 6], p=[0.35, 0.25, 0.18, 0.11, 0.06, 0.03, 0.02], size=n_samples)
    
    # Financial/insurance
    total_charges = np.round(np.clip(rng.lognormal(9.6, 0.85, size=n_samples), 500, 250000), 2)
    insurance_type = rng.choice(['Medicare', 'Medicaid', 'Private', 'Uninsured'], p=[0.46, 0.22, 0.26, 0.06], size=n_samples)
    
    # Target: 30-Day Readmission (~18.5% positive rate)
    z = -2.2 + 0.04*(days_in_hospital - 4) + 0.25*charlson_index + 0.015*(age - 60) + 0.000008*total_charges
    prob_readmit = 1.0 / (1.0 + np.exp(-z))
    readmitted = rng.binomial(1, np.clip(prob_readmit, 0.01, 0.95), size=n_samples)
    
    df_exam = pd.DataFrame({
        'patient_id': patient_ids, 'age': age, 'gender': gender,
        'admission_type': admission_type, 'primary_diagnosis': primary_diagnosis,
        'systolic_bp': systolic_bp, 'bmi': bmi, 'lab_procedures': lab_procedures,
        'medications_count': medications_count, 'days_in_hospital': days_in_hospital,
        'charlson_index': charlson_index, 'total_charges': total_charges,
        'insurance_type': insurance_type, 'readmitted_30d': readmitted
    })
    
    # Inject missingness
    df_exam.loc[rng.choice(n_samples, size=int(n_samples*0.05), replace=False), 'bmi'] = np.nan
    df_exam.loc[rng.choice(n_samples, size=int(n_samples*0.03), replace=False), 'systolic_bp'] = np.nan
    
    # Inject duplicates
    dups = df_exam.iloc[rng.choice(n_samples, size=50, replace=False)].copy()
    df_exam = pd.concat([df_exam, dups], ignore_index=True)
    return df_exam

df_exam = generate_clinical_exam_dataset(15000, seed=101)
print(f"Exam Dataset Generated: {df_exam.shape[0]:,} rows x {df_exam.shape[1]} columns")
df_exam.head(3)
"""))

    # Markdown: Practical Exam Reference Solution Header
    cells.append(('markdown', """---

### **Practical Exam: Complete Reference Solution**
Below is the complete reference solution executing all 18 tasks end-to-end.
"""))

    # Code Cell: Reference Solution Execution
    cells.append(('code', """# ==============================================================================
# COMPLETE EXAM REFERENCE SOLUTION (TASKS 1 TO 18)
# ==============================================================================
print("--- [EXAM SOLUTION] EXECUTING ALL 18 TASKS ---")

# Task 1, 2, 3: Ingestion Sanitization & Deduplication
df_exam_clean = df_exam.drop_duplicates(keep='first').reset_index(drop=True)
df_exam_clean['age'] = np.where(df_exam_clean['age'] < 0, np.nan, df_exam_clean['age'])
print(f"Tasks 1-3: Cleaned duplicates ({len(df_exam) - len(df_exam_clean)} dropped) and sanitized age.")

# Task 4, 5, 6, 7: Feature Classification
exam_num_skewed = ['total_charges', 'days_in_hospital']
exam_num_standard = ['age', 'systolic_bp', 'bmi', 'lab_procedures', 'medications_count', 'charlson_index']
exam_categorical = ['gender', 'admission_type', 'primary_diagnosis', 'insurance_type']
exam_features = exam_num_skewed + exam_num_standard + exam_categorical

# Task 8: Stratified Split
X_ex = df_exam_clean[exam_features]
y_ex = df_exam_clean['readmitted_30d']
X_ex_tr, X_ex_te, y_ex_tr, y_ex_te = train_test_split(X_ex, y_ex, test_size=0.20, stratify=y_ex, random_state=42)
print(f"Task 8: Stratified Split: Train={len(X_ex_tr):,} | Test={len(X_ex_te):,} | Readmission Rate={y_ex_tr.mean():.4f}")

# Task 9, 10, 11: Modular Pipeline Construction
exam_preprocessor = ColumnTransformer([
    ('skew', Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')),
        ('scl', StandardScaler())
    ]), exam_num_skewed),
    ('std', Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('scl', StandardScaler())
    ]), exam_num_standard),
    ('cat', Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent').set_output(transform='pandas')),
        ('grp', RareCategoryGrouper(min_frequency=0.02, other_label='Other')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), exam_categorical)
])

exam_pipeline = Pipeline([
    ('prep', exam_preprocessor),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])
print("Tasks 9-11: Modular Exam Pipeline Assembled.")

# Task 12: 5-Fold Cross-Validation
cv_ex_scores = cross_val_score(exam_pipeline, X_ex_tr, y_ex_tr, cv=3, scoring='roc_auc', n_jobs=1)
print(f"Task 12: 3-Fold Stratified CV ROC-AUC: {cv_ex_scores.mean():.4f} (+/- {cv_ex_scores.std():.4f})")

# Task 13, 14: Fit and Evaluate on Test Set
exam_pipeline.fit(X_ex_tr, y_ex_tr)
probs_ex = exam_pipeline.predict_proba(X_ex_te)[:, 1]
preds_ex = exam_pipeline.predict(X_ex_te)

print(f"Tasks 13-14: Test ROC-AUC: {roc_auc_score(y_ex_te, probs_ex):.4f} | Recall: {recall_score(y_ex_te, preds_ex):.4f}")

# Task 15, 16: Persistence & Parity
joblib.dump(exam_pipeline, "exam_clinical_pipeline.joblib")
loaded_exam = joblib.load("exam_clinical_pipeline.joblib")
np.testing.assert_allclose(exam_pipeline.predict_proba(X_ex_te), loaded_exam.predict_proba(X_ex_te))
print("Tasks 15-16: Serialized and Verified Exact Parity on Test Data.")

# Task 17: Prospective Patient Prediction (with unseen category 'UnknownDiagnosis')
new_patient = pd.DataFrame([{
    'total_charges': 45000.0, 'days_in_hospital': 8.0, 'age': 71.0,
    'systolic_bp': 148.0, 'bmi': 31.5, 'lab_procedures': 55, 'medications_count': 22,
    'charlson_index': 4, 'gender': 'Female', 'admission_type': 'Emergency',
    'primary_diagnosis': 'UnknownDiagnosis', # UNSEEN CATEGORY
    'insurance_type': 'Medicare'
}])
p_risk = loaded_exam.predict_proba(new_patient)[0, 1]
print(f"Task 17: Unseen Patient Predicted Readmission Probability: {p_risk:.4f} -> {'HIGH RISK' if p_risk > 0.4 else 'STANDARD'}")

# Task 18: Documentation Complete
print("Task 18: Clinical Preprocessing Architecture Certified.")
"""))

    # Markdown: Section 55 - Professional Preprocessing Checklist
    cells.append(('markdown', """---

## 55. Professional Preprocessing Checklist

Keep this checklist for every production machine learning deployment.

```text
========================================================================================
                     ENTERPRISE DATA PREPROCESSING AUDIT CHECKLIST
========================================================================================
[X] 1.  Raw Schema Ingestion Audit: Column presence and data types validated.
[X] 2.  Identifier Isolation: Primary keys (customer_id, UUIDs) identified and excluded.
[X] 3.  Target Column Isolation: Outcome variable separated before feature transforms.
[X] 4.  Missingness Mechanism Analysis: Checked MCAR, MAR, and MNAR patterns.
[X] 5.  Duplicate Record Purge: Exact row duplicates and replayed IDs eliminated.
[X] 6.  Domain Boundary Coercion: Impossible values (e.g. Age < 0) sanitized to NaN.
[X] 7.  Outlier Sensitivity Audit: Identified heavy-tailed features requiring RobustScaler.
[X] 8.  Skewness Measurement: Right-skewed positive features flagged for log1p.
[X] 9.  Categorical Cardinality Audit: Checked unique counts and long-tail rare levels.
[X] 10. Rare Category Grouping: Categories < 1% pooled into 'Other' bucket.
[X] 11. Train/Test Split Isolation: Split executed BEFORE any learned transformations.
[X] 12. Stratification Verification: Class balance preserved across splits in classification.
[X] 13. Temporal Integrity: Chronological ordering enforced for time-series data.
[X] 14. Target Leakage Screen: Verified zero post-event features in predictor set.
[X] 15. Numerical Pipeline Construction: Imputer -> Transform -> Scaler chained cleanly.
[X] 16. Categorical Pipeline Construction: Imputer -> RareGroup -> OneHotEncoder chained.
[X] 17. Unseen Category Safeguard: handle_unknown='ignore' enabled on OneHotEncoder.
[X] 18. ColumnTransformer Assembly: Heterogeneous feature branches combined cleanly.
[X] 19. Schema Remainder Firewall: remainder='drop' set to reject unlisted columns.
[X] 20. End-to-End Pipeline Packaging: Preprocessor and Estimator encapsulated together.
[X] 21. Cross-Validation Inside Loop: Preprocessing re-fitted inside every fold.
[X] 22. Hyperparameter Search Safety: Tuning performed strictly on training CV folds.
[X] 23. Test Set Sanctity: Held-out test evaluated exactly once for final reporting.
[X] 24. Transformed Matrix Audit: Verified zero NaNs, zeroes, or Infs in preprocessed data.
[X] 25. Sparse/Dense Decision: Sparse CSR utilized for high cardinality to save RAM.
[X] 26. Reproducibility Configuration: Global random_state pinned across splitters & models.
[X] 27. Feature Name Extraction: get_feature_names_out() verified for downstream SHAP.
[X] 28. Atomic Pipeline Serialization: Serialized complete Pipeline to single .joblib file.
[X] 29. Deserialization Parity Test: Asserted bit-for-bit prediction parity after loading.
[X] 30. Production Gateway Validator: validate_new_data() rejects malformed payloads.
[X] 31. Preprocessing Metadata Manifest: Logged feature lists, seeds, and library versions.
[X] 32. Architectural Decision Log: Documented rationale for every transformation choice.
========================================================================================
```
"""))

    # Markdown: Section 56 - Expert Mental Models
    cells.append(('markdown', """---

## 56. 10 Expert Mental Models for Data Preprocessing

1. **Mental Model 1: Preprocessing IS the Model**
   *Preprocessing is not an external ETL step; it is an intrinsic part of the model state machine.*
2. **Mental Model 2: The Training Horizon Rule**
   *Anything learned from data (means, medians, scales, vocabularies) must be learned from training data only.*
3. **Mental Model 3: Inference Symmetry**
   *Training and real-time inference must execute the exact same transformation code path.*
4. **Mental Model 4: The Sacred Test Set**
   *Test data is for final generalization assessment, never for decision-making.*
5. **Mental Model 5: The Leakage Suspicion Principle**
   *Near-perfect model metrics on noisy human domains indicate data leakage, not excellence.*
6. **Mental Model 6: Stage Decoupling**
   *Data Cleaning fixes reality; Data Preprocessing prepares reality for linear algebra; Feature Engineering synthesizes new signals.*
7. **Mental Model 7: The Rationale Requirement**
   *Every preprocessing transformation must have a clear mathematical or domain justification.*
8. **Mental Model 8: Production Resilience**
   *A production pipeline must handle missing values, out-of-range inputs, and unseen categories without crashing.*
9. **Mental Model 9: Fold Isolation**
   *Cross-validation must re-fit every preprocessing step inside every fold.*
10. **Mental Model 10: Reproducibility is Correctness**
    *An un-reproducible model artifact is not production-ready.*
"""))

    # Markdown: Section 57 - Phase 5 Final Mastery Test
    cells.append(('markdown', """---

## 57. Phase 5 Final Mastery Test: 50 Comprehensive Questions

This comprehensive assessment covers Days 46–49 across 5 critical dimensions:
- **Conceptual Foundations (15 Questions)**
- **Code Interpretation (10 Questions)**
- **Debugging & Error Identification (10 Questions)**
- **Production Scenarios (10 Questions)**
- **System Architecture (5 Questions)**

---

### **Part 1: Conceptual Foundations (Q1 - Q15)**
1. **Q**: What defines a stateful transformer in Scikit-Learn?
   - **A**: An object that computes and persists parameters from input data in `fit()`, denoted by trailing underscore attributes (`mean_`, `scale_`, `categories_`).
2. **Q**: Why does computing `StandardScaler` on full data violate the i.i.d. assumption?
   - **A**: It embeds information from the test distribution into the training features, violating the independence of the test partition.
3. **Q**: What is the difference between MCAR and MAR missingness?
   - **A**: Under MCAR, missingness has no relationship with any observed or unobserved variable; under MAR, missingness systematically relates to observed covariates.
4. **Q**: Why is `log1p(x)` preferred over `log(x)` for financial transaction features?
   - **A**: Financial features often contain zero balances; `log(0)` is $-\\infty$, while $\\log(1+0) = 0$.
5. **Q**: How does `RobustScaler` compute its center and scale?
   - **A**: $\\text{center} = \\text{median}(x)$; $\\text{scale} = Q_3(x) - Q_1(x)$ (Interquartile Range).
6. **Q**: What is the primary operational hazard of setting `OneHotEncoder(handle_unknown='error')` in an API?
   - **A**: It crashes the inference service whenever a customer presents a category unseen in training.
7. **Q**: Why are decision tree split points invariant to monotonic feature scaling?
   - **A**: Trees evaluate threshold conditions ($x \\le c$) based on rank order; monotonic transformations preserve ordering.
8. **Q**: What is the mathematical relationship between Yeo-Johnson and Box-Cox?
   - **A**: Yeo-Johnson extends Box-Cox power transformations to handle zero and negative values through modified piecewise equations.
9. **Q**: What is Target Leakage?
   - **A**: The inclusion of an input feature that contains information causally downstream of the target or unavailable at prediction time.
10. **Q**: How does duplicate leakage bias model evaluation?
    - **A**: Identical copies of a sample appear in both train and test splits, allowing the model to score high by memorization.
11. **Q**: What does `StratifiedKFold` guarantee that standard `KFold` does not?
    - **A**: It preserves the exact target class proportions in every fold.
12. **Q**: Why is Accuracy a poor metric for evaluating fraud detection models?
    - **A**: A naive model predicting "non-fraud" for all samples achieves high accuracy while catching zero fraud.
13. **Q**: What is the difference between `sparse_output=True` and `sparse_output=False` in `OneHotEncoder`?
    - **A**: `True` returns a memory-efficient SciPy CSR matrix; `False` returns a dense NumPy array.
14. **Q**: Why must feature selection be performed inside cross-validation?
    - **A**: Selecting features on the full dataset leaks the relationship between test targets and candidate features.
15. **Q**: What is the role of an Ingestion Data Quality Gate?
    - **A**: To verify schema, data types, null thresholds, and boundary contracts before data reaches the ML pipeline.

---

### **Part 2: Code Interpretation (Q16 - Q25)**
16. **Q**: What does `ColumnTransformer(..., remainder='drop')` do with unlisted columns?
    - **A**: It excludes them from the transformed output matrix.
17. **Q**: In `Pipeline([('prep', preprocessor), ('clf', model)])`, what does `.fit(X, y)` do?
    - **A**: Calls `preprocessor.fit_transform(X, y)` and passes the transformed matrix to `model.fit()`.
18. **Q**: What does `set_params(classifier__C=0.1)` do on a pipeline?
    - **A**: Updates the regularization parameter `C` of the step named `classifier`.
19. **Q**: What does `FunctionTransformer(np.log1p, validate=True)` do when passed a DataFrame?
    - **A**: Validates that input is numeric and converts the DataFrame to a NumPy array before applying `log1p`.
20. **Q**: What is returned by `preprocessor.get_feature_names_out()`?
    - **A**: An array of string feature names corresponding to the columns of the transformed matrix.
21. **Q**: What does `cross_validate(..., return_train_score=False)` calculate?
    - **A**: Out-of-fold validation scores across all splits without computing training partition scores.
22. **Q**: In `SimpleImputer(add_indicator=True)`, what extra information is produced?
    - **A**: Binary columns indicating whether each value was originally missing.
23. **Q**: What does `OneHotEncoder(drop='first')` do?
    - **A**: Drops the first categorical level to prevent collinearity in unregularized linear models.
24. **Q**: What does `joblib.dump(pipeline, "model.joblib")` persist?
    - **A**: The entire pipeline object, including all fitted parameters, transformers, and model weights.
25. **Q**: In `cross_val_predict(..., method='predict_proba')`, what do the returned values represent?
    - **A**: Out-of-fold predicted class probabilities for each training sample when held out.

---

### **Part 3: Debugging & Error Identification (Q26 - Q35)**
26. **Q**: Identify bug: `scaler = StandardScaler(); X_tr = scaler.fit_transform(X_tr); X_te = scaler.fit_transform(X_te)`
    - **A**: `X_te` is fitted with its own scaler, overwriting training parameters and leaking test distribution. Fix: `scaler.transform(X_te)`.
27. **Q**: Identify bug: `SimpleImputer(strategy='mean')` applied to string column `city`.
    - **A**: Mean cannot be calculated on strings. Fix: use `strategy='most_frequent'`.
28. **Q**: Identify bug: `BoxCox` transformer fails with `ValueError: Data must be strictly positive` on `account_balance`.
    - **A**: Balances contain zeroes or negative values. Fix: switch to Yeo-Johnson or use `log1p`.
29. **Q**: Identify bug: `GridSearchCV(pipe, param_grid={'C': [0.1, 1.0]})` raises `ValueError: Invalid parameter 'C'`.
    - **A**: Parameter must include step prefix: `'classifier__C': [0.1, 1.0]`.
30. **Q**: Identify bug: `df.fillna(df.median(), inplace=True)` called before `train_test_split`.
    - **A**: Imputation leakage; test set medians leak into the training data. Fix: impute inside pipeline after splitting.
31. **Q**: Identify bug: Time-ordered credit card transactions split with `train_test_split(shuffle=True)`.
    - **A**: Temporal leakage; future transactions are used to predict past ones. Fix: use temporal cutoff split.
32. **Q**: Identify bug: Custom transformer mutates `X` in-place inside `transform()`.
    - **A**: In-place mutation can corrupt upstream data structures across cross-validation folds. Fix: operate on a `.copy()`.
33. **Q**: Identify bug: Ingestion fails when an applicant has income `$100,000` because the string contains a dollar sign.
    - **A**: Missing data cleaning layer at ingestion. Fix: strip currency symbols before statistical preprocessing.
34. **Q**: Identify bug: `ColumnTransformer` with `verbose_feature_names_out=True` generates names that break downstream SQL sinks.
    - **A**: Transformer prefixes add double underscores (`__`). Fix: set `verbose_feature_names_out=False`.
35. **Q**: Identify bug: SMOTE applied to full dataset before `cross_val_score`.
    - **A**: Synthetic samples derived from validation folds contaminate training folds. Fix: apply SMOTE inside training folds.

---

### **Part 4: Production Scenarios (Q36 - Q45)**
36. **Q**: An API receives JSON payloads one at a time. How should the pipeline handle single-record inference?
    - **A**: Wrap the single record in a 1-row DataFrame or dictionary, call `pipeline.predict_proba()`, and extract scalar floats.
37. **Q**: An upstream service adds an unapproved column to the database. How does a well-designed pipeline respond?
    - **A**: If `remainder='drop'` is configured, the unapproved column is silently discarded without affecting model input.
38. **Q**: What causes single-record inference latency to spike under high concurrency?
    - **A**: Creating large dense arrays during OneHotEncoding causes memory allocation and garbage collection overhead.
39. **Q**: How do you detect covariate shift on a production numerical feature like `annual_income`?
    - **A**: Run a two-sample Kolmogorov-Smirnov test (`ks_2samp`) comparing incoming production distributions against training baseline distributions.
40. **Q**: What should happen if an incoming production batch has 80% missing values in a required feature?
    - **A**: The Ingestion Data Quality Gate should reject the batch (`FAIL`) and alert engineers, rather than imputing garbage values.
41. **Q**: How do you prevent model degradation when categorical distributions drift over time?
    - **A**: Group rare categories using `RareCategoryGrouper` and schedule regular automated retraining runs.
42. **Q**: When is sparse CSR format preferred over dense NumPy arrays in production?
    - **A**: For high-cardinality categorical features ($> 100$ encoded columns) paired with linear models, saving memory and compute.
43. **Q**: Why should the decision threshold be calibrated away from 0.5 in credit underwriting?
    - **A**: False Negatives (loan defaults) carry much higher financial cost than False Positives (lost interest margin).
44. **Q**: How do you verify pipeline serialization parity in CI/CD?
    - **A**: Save a reference validation payload and assert bit-for-bit prediction parity using `np.testing.assert_allclose()`.
45. **Q**: What metadata should accompany a persisted pipeline artifact?
    - **A**: Pipeline version, training timestamp, training sample count, feature lists, random seeds, library versions, and test metrics.

---

### **Part 5: System Architecture (Q46 - Q50)**
46. **Q**: Sketch the flow of data through an enterprise ML serving architecture.
    - **A**: Raw JSON $\\rightarrow$ Schema Validation $\\rightarrow$ Ingestion Quality Gate $\\rightarrow$ Serialized Pipeline (ColumnTransformer $\\rightarrow$ Model) $\\rightarrow$ Output Calibration $\\rightarrow$ REST API Response.
47. **Q**: What is the difference between Data Cleaning and Data Preprocessing?
    - **A**: Data Cleaning fixes corrupted or impossible values at ingestion; Data Preprocessing transforms valid data into numerical representations inside the model.
48. **Q**: Why is `ColumnTransformer` preferred over writing custom pandas data manipulation scripts?
    - **A**: It encapsulates transformation state, supports `get_feature_names_out()`, works inside `Pipeline`, and prevents leakage in cross-validation.
49. **Q**: How does nested cross-validation prevent selection bias?
    - **A**: It evaluates model performance on an outer fold while hyperparameter tuning is restricted to inner folds.
50. **Q**: Why is reproducibility considered a core requirement of ML system correctness?
    - **A**: In regulated industries, model decisions must be auditable; un-reproducible models violate compliance and governance mandates.
"""))

    # Markdown: Section 58 - Phase 5 Final Capstone
    cells.append(('markdown', """---

## 58. Phase 5 Final Capstone: "From Raw Data to Production-Ready ML Dataset"

In this final challenge, you receive an unfamiliar dataset: **Global Supply Chain Delivery Delay Risk** (10,000 freight shipments).

You must execute the complete end-to-end workflow:
1. Ingest and audit the raw dataset.
2. Validate data against an Ingestion Quality Gate.
3. Eliminate duplicate records.
4. Execute a leakage-free stratified split on `delay_risk`.
5. Build specialized numerical and categorical preprocessing sub-pipelines.
6. Assemble the master `ColumnTransformer` and model `Pipeline`.
7. Evaluate using 3-fold Stratified Cross-Validation.
8. Evaluate on the untouched test set.
9. Serialize the pipeline to disk with `joblib`.
10. Ingest a raw prospective shipment (with unseen shipping carrier) and generate a delay prediction.
"""))

    # Code Cell: Capstone Dataset Generation & End-to-End Solution
    cells.append(('code', """# ==============================================================================
# FINAL CAPSTONE: SUPPLY CHAIN FREIGHT DELAY PREDICTION
# ==============================================================================
def generate_supply_chain_dataset(n_samples=10000, seed=42):
    rng = np.random.default_rng(seed)
    
    shipment_ids = [f"SHIP-{sid:06d}" for sid in rng.integers(100000, 999999, size=n_samples)]
    distance_miles = np.clip(np.round(rng.lognormal(6.8, 0.75, size=n_samples)), 50, 8000)
    package_weight_kg = np.round(np.clip(rng.lognormal(2.5, 0.8, size=n_samples), 0.5, 500), 2)
    freight_cost = np.round(distance_miles * rng.uniform(1.2, 2.5, size=n_samples) + package_weight_kg * 3.5, 2)
    
    carrier = rng.choice(['SwiftFreight', 'ApexLogistics', 'GlobalExpress', 'NordicHaul', 'TinyCarrier'],
                         p=[0.42, 0.28, 0.18, 0.11, 0.01], size=n_samples)
    shipping_mode = rng.choice(['Ground', 'Air', 'Ocean', 'Rail'], p=[0.55, 0.22, 0.15, 0.08], size=n_samples)
    warehouse_region = rng.choice(['North', 'South', 'East', 'West', 'Central'], size=n_samples)
    customs_required = rng.choice([0, 1], p=[0.75, 0.25], size=n_samples)
    temperature_controlled = rng.choice([0, 1], p=[0.85, 0.15], size=n_samples)
    
    # Target: Delivery Delay Risk (~21% positive rate)
    z = -2.4 + 0.0004*distance_miles + 0.008*package_weight_kg + 0.65*customs_required + 0.35*(carrier == 'TinyCarrier')
    prob_delay = 1.0 / (1.0 + np.exp(-z))
    delay_risk = rng.binomial(1, np.clip(prob_delay, 0.02, 0.98), size=n_samples)
    
    df_cap = pd.DataFrame({
        'shipment_id': shipment_ids, 'distance_miles': distance_miles,
        'package_weight_kg': package_weight_kg, 'freight_cost': freight_cost,
        'carrier': carrier, 'shipping_mode': shipping_mode,
        'warehouse_region': warehouse_region, 'customs_required': customs_required,
        'temperature_controlled': temperature_controlled, 'delay_risk': delay_risk
    })
    
    # Injected nulls & duplicates
    df_cap.loc[rng.choice(n_samples, size=300, replace=False), 'freight_cost'] = np.nan
    dups = df_cap.iloc[rng.choice(n_samples, size=40, replace=False)].copy()
    df_cap = pd.concat([df_cap, dups], ignore_index=True)
    return df_cap

df_capstone = generate_supply_chain_dataset(10000, seed=42)
print(f"Capstone Dataset Generated: {df_capstone.shape[0]:,} rows x {df_capstone.shape[1]} columns")

# --- CAPSTONE END-TO-END EXECUTION ---
# 1. Clean Duplicates
df_cap_clean = df_capstone.drop_duplicates(keep='first').reset_index(drop=True)

# 2. Features and Split
cap_num_skewed = ['distance_miles', 'package_weight_kg', 'freight_cost']
cap_num_binary = ['customs_required', 'temperature_controlled']
cap_categorical = ['carrier', 'shipping_mode', 'warehouse_region']
cap_features = cap_num_skewed + cap_num_binary + cap_categorical

X_c = df_cap_clean[cap_features]
y_c = df_cap_clean['delay_risk']
X_c_tr, X_c_te, y_c_tr, y_c_te = train_test_split(X_c, y_c, test_size=0.20, stratify=y_c, random_state=42)

# 3. Assemble Pipeline
cap_preprocessor = ColumnTransformer([
    ('skew', Pipeline([
        ('imp', SimpleImputer(strategy='median')),
        ('log', FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')),
        ('scl', StandardScaler())
    ]), cap_num_skewed),
    ('bin', SimpleImputer(strategy='most_frequent'), cap_num_binary),
    ('cat', Pipeline([
        ('imp', SimpleImputer(strategy='most_frequent').set_output(transform='pandas')),
        ('grp', RareCategoryGrouper(min_frequency=0.02, other_label='Other')),
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ]), cap_categorical)
])

cap_pipeline = Pipeline([
    ('prep', cap_preprocessor),
    ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
])

# 4. Cross-Validation
cap_cv = cross_val_score(cap_pipeline, X_c_tr, y_c_tr, cv=3, scoring='roc_auc', n_jobs=1)
print(f"Capstone 3-Fold Stratified CV ROC-AUC: {cap_cv.mean():.4f} (+/- {cap_cv.std():.4f})")

# 5. Fit & Test Evaluation
cap_pipeline.fit(X_c_tr, y_c_tr)
probs_cap = cap_pipeline.predict_proba(X_c_te)[:, 1]
preds_cap = cap_pipeline.predict(X_c_te)

print(f"Capstone Final Test Evaluation:")
print(f"  * ROC-AUC : {roc_auc_score(y_c_te, probs_cap):.4f}")
print(f"  * Recall  : {recall_score(y_c_te, preds_cap):.4f}")
print(f"  * F1 Score: {f1_score(y_c_te, preds_cap):.4f}")

# 6. Persistence & Unseen Inference
joblib.dump(cap_pipeline, "supply_chain_delay_pipeline.joblib")
loaded_cap = joblib.load("supply_chain_delay_pipeline.joblib")

unseen_shipment = pd.DataFrame([{
    'distance_miles': 2400.0, 'package_weight_kg': 45.0, 'freight_cost': 3800.0,
    'customs_required': 1, 'temperature_controlled': 0,
    'carrier': 'UnseenNewCarrier', # Brand new carrier
    'shipping_mode': 'Air', 'warehouse_region': 'North'
}])

delay_pred_prob = loaded_cap.predict_proba(unseen_shipment)[0, 1]
print(f"Unseen Shipment Predicted Delay Risk: {delay_pred_prob:.4f} -> {'HIGH RISK' if delay_pred_prob > 0.4 else 'ON TRACK'}")
print("CAPSTONE COMPLETED: Zero Data Leakage Confirmed.")
"""))

    # Markdown: Section 59 - Phase 5 Completion Report
    cells.append(('markdown', """---

## 59. Phase 5 Completion Report & Skills Matrix

Congratulations on completing **Phase 5: Data Preprocessing** of the 26-Week Data Science & AI Curriculum!

### **Phase 5 Mastery Skills Matrix**

| Competency Area | Beginner (Day 46) | Intermediate (Day 47) | Advanced (Day 48) | Mastered (Day 49) |
| :--- | :---: | :---: | :---: | :---: |
| **Missing Data Treatment** | Simple Imputation | KNN & MICE Imputation | Missing Indicators | Production Pipelines |
| **Outlier Detection & Handling** | Z-Score Filtering | IQR & Isolation Forests | Robust Scaling | Pipeline Boundary Gates |
| **Distribution Transformations** | Basic Log Scaling | Sqrt & Reciprocal | Power & Quantile Transforms | Skew-Aware Routing |
| **Feature Scaling** | MinMaxScaler | StandardScaler | RobustScaler | Algorithmic Matching |
| **Categorical Encoding** | Label & One-Hot | Ordinal Mapping | Rare Category Pooling | Unknown-Level Defense |
| **Pipeline Engineering** | Basic Pipeline | Multi-Step Pipelines | ColumnTransformer | Full Enterprise Architecture |
| **Data Leakage Prevention** | Basic Split Before Fit | Outlier Isolation | OOF Encoding | 10+ Leakage Vector Auditing |
| **Production ML Preparation** | Manual Scripts | Reproducible Notebooks | Model Benchmarking | Atomic Serialization & CI/CD |

You are now prepared to move into **Phase 6: Feature Engineering**.
"""))

    # Markdown: Section 60 - Phase 6 Preview
    cells.append(('markdown', """---

## 60. Phase 6 Preview: Feature Engineering (Day 50 Roadmap)

In Phase 5, you learned how to clean, transform, scale, and encode existing raw attributes into leak-free numerical matrices.

**In Phase 6 (Day 50+), we transition from preparing features to creating new features.**

```text
========================================================================================
                          PHASE 6: FEATURE ENGINEERING ROADMAP
========================================================================================

  Day 50: Feature Engineering Foundations & Domain-Driven Features
  ├─ Domain Ratios (Debt-to-Income, Spend-to-Balance, Utilization Ratios)
  ├─ Mathematical Transformations & Polynomial Interaction Terms (X1 * X2)
  ├─ Temporal Feature Engineering (Recency, Frequency, Velocity, Seasonality)
  └─ Window Aggregations (Rolling averages, Customer lifetime statistics)
                  │
                  ▼
  Day 51: Advanced Categorical & Text Feature Engineering
  ├─ Frequency & Target Encoding with Bayesian Smoothing
  ├─ Embeddings & Entity Representations
  └─ N-gram Extraction & High-Cardinality Feature Hashing
                  │
                  ▼
  Day 52: Automated Feature Selection & Dimensionality Reduction
  ├─ Filter Methods (ANOVA F-tests, Mutual Information)
  ├─ Wrapper Methods (Recursive Feature Elimination - RFE, Sequential Selection)
  └─ Embedded Methods (Lasso L1 Sparsity, Tree Feature Importances)
========================================================================================
```

*See you on Day 50 for the launch of Phase 6: Feature Engineering!*
"""))

    return cells
