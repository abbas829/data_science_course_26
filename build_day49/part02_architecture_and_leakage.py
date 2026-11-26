"""
part02_architecture_and_leakage.py
Sections 8 to 15:
- Section 8: Preprocessing Architecture (Detailed ASCII & Mathematical Workflow)
- Section 9: Train / Validation / Test Design (Train vs Val vs Test; Train + CV vs Test)
- Section 10: Why Split Before Preprocessing? (Numerical Demonstration of Leakage)
- Section 11: Preprocessing Leakage (10 Concrete Examples: Incorrect vs Explanation vs Correct)
- Section 12: Target Leakage (Post-event Features & Operational Validity Checklist)
- Section 13: Temporal Leakage (Time-travel in tabular ML & Temporal Cutoff Splitting)
- Section 14: Duplicate Leakage (Train/Test Contamination & Memorization Inflation)
- Section 15: Feature Types (Vectorized Classification & ID Stripping Logic)
"""

def get_cells():
    cells = []

    # Markdown: Section 8 - Preprocessing Architecture
    cells.append(('markdown', """---

## 8. Complete Preprocessing Architecture

Data preprocessing is often incorrectly treated as an arbitrary series of script operations. In production-grade machine learning, preprocessing is a **directed acyclic graph (DAG)** of operations where each node strictly preserves out-of-fold statistical boundaries.

```text
========================================================================================
                          ENTERPRISE PREPROCESSING ARCHITECTURE
========================================================================================
                                    RAW DATA PAYLOAD
                                           │
                                           ▼
                                 DATA QUALITY GATE
                     [Structural, Null %, Boundary, Temporal Rules]
                                           │
                                           ▼
                              ROW-LEVEL SANITIZATION
                  [Drop Duplicates, Deduplicate Primary Key CUST-ID]
                                           │
                                           ▼
                               TRAIN / TEST SPLIT (80/20)
                       [Isolated BEFORE Any Parameter Estimation]
                                           │
             ┌─────────────────────────────┴─────────────────────────────┐
             ▼                                                           ▼
     TRAINING PARTITION (80%)                                   TEST PARTITION (20%)
   [Parameters Learned STRICTLY Here]                     [Transformed Passively Using Train Stats]
             │                                                           │
             ▼                                                           │
   FEATURE IDENTIFICATION                                                │
   ├─ Numeric: Skewed Positive (log1p)                                   │
   ├─ Numeric: Outlier Heavy (RobustScaler)                              │
   ├─ Numeric: General (StandardScaler)                                  │
   ├─ Categorical: Multi-level (Rare Grouping + One-Hot)                 │
   └─ Stripped: Identifiers (customer_id), Timestamps                    │
             │                                                           │
   ┌─────────┴─────────────────────────────────────────┐                 │
   ▼                                                   ▼                 │
NUMERICAL BRANCH                               CATEGORICAL BRANCH        │
   │                                                   │                 │
1. SimpleImputer(strategy='median')             1. SimpleImputer(strategy='most_frequent')
   │                                                   │                 │
2. Non-linear Transformation (log1p)            2. RareCategoryGrouper(min_freq=0.01)
   │                                                   │                 │
3. Scaling (StandardScaler / RobustScaler)      3. OneHotEncoder(handle_unknown='ignore')
   │                                                   │                 │
   └─────────────────────────┬─────────────────────────┘                 │
                             ▼                                           │
                  COLUMN TRANSFORMER ASSET                               │
                  [Fitted state stored in memory]                        │
                             │                                           │
                             ├───────────────────────────────────────────┘
                             ▼
                  ESTIMATOR (e.g., LogisticRegression / Ensemble)
                             │
                             ▼
                  EVALUATION & INFERENCE ARTIFACT
========================================================================================
```

### **Core Invariants of the Architecture**
1. **Stateless vs. Stateful Transformations**:
   - *Stateless operations* (e.g. `np.log1p`, row-level timestamp parsing, stripping whitespace) do not compute parameters from the sample. They can conceptually be executed anywhere, but best practice keeps them inside reproducible pipelines.
   - *Stateful operations* (e.g. `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `PCA`) calculate parameters ($\mu, \sigma, \text{quantiles}$, vocabulary sets). **These must be fitted exclusively on training data.**
2. **Column Transformer Encapsulation**: Heterogeneous tabular data requires parallel sub-pipelines for numerical and categorical features, which are then concatenated horizontally.
"""))

    # Markdown: Section 9 - Train / Validation / Test Design
    cells.append(('markdown', """---

## 9. Train / Validation / Test Design

The division of data into disjoint partitions is the foundation of scientific validation. Conflating the role of these partitions leads to catastrophic overfitting and misleading offline validation scores.

```text
+-------------------------------------------------------------------------------+
|                               FULL HISTORICAL DATASET                         |
+-------------------------------------------------------------------------------+
                                        │
                    ┌───────────────────┴───────────────────┐
                    ▼                                       ▼
    TRAINING + VALIDATION POOL (80%)                FINAL TEST SET (20%)
    (Model fitting & hyperparameter tuning)         (Held-out, untouched until final signoff)
                    │
        ┌───────────┴───────────┐
        ▼                       ▼
    TRAIN (64%)             VALIDATION (16%)
    (Parameter estimation)  (Model comparison & tuning)
```

### **The Two Primary Validation Strategies**

#### **Strategy A: Fixed Three-Way Split (Train / Validation / Test)**
- **Allocation**: $60\\% - 70\\%$ Train, $15\\% - 20\\%$ Validation, $15\\% - 20\\%$ Test.
- **When to Use**: Large datasets ($N > 200,000$ rows) where training a single model is computationally expensive (e.g. Deep Learning, complex GBDTs) and random partitions yield minimal sample variance.

#### **Strategy B: $K$-Fold Cross-Validation with Held-Out Test (Train+CV / Test)**
- **Allocation**: $80\\%$ Train Pool (evaluated via 5-Fold Stratified CV), $20\\%$ Held-out Test.
- **When to Use**: Tabular datasets ($1,000 \\le N \\le 200,000$) where model training takes seconds/minutes. Every training sample is utilized for both training and out-of-fold validation, yielding lower variance estimates of generalization performance.

> **The Golden Law of Testing**: The final Test Set must be accessed **exactly once**. If you tune a hyperparameter or change a preprocessing strategy because test performance changed, your test set is contaminated and has become a validation set.
"""))

    # Markdown: Section 10 - Why Split Before Preprocessing? Numerical Demonstration
    cells.append(('markdown', """---

## 10. Why Split Before Preprocessing? A Mathematical Demonstration

To understand the mathematical reality of preprocessing leakage, consider what happens when feature scaling is executed across an entire dataset before splitting.

Let a dataset $X$ consist of $N$ observations, partitioned into training set $X_{\\text{train}}$ ($n_{\\text{tr}}$ samples) and test set $X_{\\text{test}}$ ($n_{\\text{te}}$ samples).

The true population mean is estimated on training data:
$$\\mu_{\\text{train}} = \\frac{1}{n_{\\text{tr}}} \\sum_{i \\in \\text{train}} x_i$$

If you scale the entire dataset prior to splitting, the transformation utilizes the global mean:
$$\\mu_{\\text{global}} = \\frac{1}{N} \\sum_{i=1}^N x_i = \\frac{n_{\\text{tr}}}{N}\\mu_{\\text{train}} + \\frac{n_{\\text{te}}}{N}\\mu_{\\text{test}}$$

Notice that $\\mu_{\\text{global}}$ contains $\\mu_{\\text{test}}$. **The test set distribution has directly contaminated the training features.**

Let us run an empirical demonstration below to show the exact parameter shift.
"""))

    # Code Cell: Numerical Demonstration of Scaling Leakage
    cells.append(('code', """# ==============================================================================
# EMPIRICAL DEMONSTRATION: SCALING LEAKAGE (INCORRECT VS CORRECT)
# ==============================================================================
# Generate synthetic feature with an extreme shift in out-of-sample data
np.random.seed(42)
n_tr = 800
n_te = 200

# Training samples from N(50, 10), Test samples from shifted distribution N(90, 15)
x_tr = np.random.normal(loc=50.0, scale=10.0, size=n_tr)
x_te = np.random.normal(loc=90.0, scale=15.0, size=n_te)

# Combined dataset
x_full = np.concatenate([x_tr, x_te]).reshape(-1, 1)

print("--- RAW DISTRIBUTION PARAMETERS ---")
print(f"True Training Mean : {np.mean(x_tr):.4f} | Std: {np.std(x_tr):.4f}")
print(f"True Test Mean     : {np.mean(x_te):.4f} | Std: {np.std(x_te):.4f}")
print(f"Global Combined Mean: {np.mean(x_full):.4f} | Std: {np.std(x_full):.4f}")

# ------------------------------------------------------------------------------
# 1. INCORRECT WORKFLOW (LEAKAGE): Scale before Split
# ------------------------------------------------------------------------------
scaler_leaked = StandardScaler()
x_full_leaked = scaler_leaked.fit_transform(x_full)

x_tr_leaked = x_full_leaked[:n_tr]
x_te_leaked = x_full_leaked[n_tr:]

# ------------------------------------------------------------------------------
# 2. CORRECT WORKFLOW (LEAK-FREE): Split then Fit on Train Only
# ------------------------------------------------------------------------------
scaler_correct = StandardScaler()
x_tr_correct = scaler_correct.fit_transform(x_tr.reshape(-1, 1))
x_te_correct = scaler_correct.transform(x_te.reshape(-1, 1))

print("\\n--- POST-SCALING COMPARISON ---")
print(f"[LEAKED]  Transformed Train Mean: {np.mean(x_tr_leaked):.4f} (Expected exactly 0.0)")
print(f"[CORRECT] Transformed Train Mean: {np.mean(x_tr_correct):.4f} (Exactly 0.0)")
print(f"Leaked Scaler Learned Mean : {scaler_leaked.mean_[0]:.4f} (Contaminated by test distribution!)")
print(f"Correct Scaler Learned Mean: {scaler_correct.mean_[0]:.4f} (Fitted strictly on training data)")
"""))

    # Markdown: Section 11 - Preprocessing Leakage: 10 Concrete Examples
    cells.append(('markdown', """---

## 11. Preprocessing Leakage: 10 Concrete Manifestations

Data leakage occurs whenever information from outside the training partition is used to produce mathematical transformations, select features, or modify the training environment.

Below are **10 concrete production leakage failure modes**, with incorrect code, mathematical explanations, and correct implementations.

---

### **1. Scaling Before Splitting**
- **Incorrect**:
  ```python
  X_scaled = StandardScaler().fit_transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
  ```
- **Why It Leaks**: Global mean $\\mu$ and standard deviation $\\sigma$ include test set values, artificially shrinking test residuals.
- **Correct**:
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y)
  scaler = StandardScaler()
  X_train = scaler.fit_transform(X_train)
  X_test = scaler.transform(X_test)
  ```

---

### **2. Mean Imputation Before Splitting**
- **Incorrect**:
  ```python
  df['income'] = df['income'].fillna(df['income'].mean())
  X_train, X_test = train_test_split(df)
  ```
- **Why It Leaks**: The imputed values in the training set reflect the test set's central tendency.
- **Correct**:
  ```python
  imputer = SimpleImputer(strategy='mean')
  X_train['income'] = imputer.fit_transform(X_train[['income']])
  X_test['income'] = imputer.transform(X_test[['income']])
  ```

---

### **3. Median Imputation Before Splitting**
- **Incorrect**:
  ```python
  X_imputed = SimpleImputer(strategy='median').fit_transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_imputed, y)
  ```
- **Why It Leaks**: Quantile and rank thresholds of test data alter the imputed training values.
- **Correct**: Fit `SimpleImputer` strictly on `X_train`, then invoke `.transform()` on `X_test`.

---

### **4. Target Encoding Before Splitting**
- **Incorrect**:
  ```python
  # Computing mean target per category on the full dataset
  cat_means = df.groupby('city')['default'].mean()
  df['city_encoded'] = df['city'].map(cat_means)
  X_train, X_test = train_test_split(df)
  ```
- **Why It Leaks**: The target variable of the test observations is directly embedded into the feature matrix! This causes massive target leakage and severely overestimates model performance.
- **Correct**: Learn categorical target mappings strictly within training folds, preferably using out-of-fold target encoding with smoothing.

---

### **5. Feature Selection Using Full Dataset**
- **Incorrect**:
  ```python
  # Selecting top 10 features correlated with target across all data
  corrs = df.corr()['target'].abs().nlargest(11).index
  X_selected = df[corrs]
  X_train, X_test, y_train, y_test = train_test_split(X_selected, y)
  ```
- **Why It Leaks**: The test set's relationship with the target influences which features are retained.
- **Correct**: Perform feature selection inside a `Pipeline` or on the training partition only.

---

### **6. Outlier Boundaries Learned From Full Dataset**
- **Incorrect**:
  ```python
  q25, q75 = df['debt'].quantile(0.25), df['debt'].quantile(0.75)
  iqr = q75 - q25
  upper_cap = q75 + 1.5 * iqr
  df['debt'] = np.clip(df['debt'], 0, upper_cap)
  ```
- **Why It Leaks**: Outlier cutoffs are informed by extreme test set events.
- **Correct**: Estimate $Q_1, Q_3$ and capping thresholds on `X_train` only; apply those exact fixed numeric boundaries to `X_test`.

---

### **7. Quantile Transformation Before Splitting**
- **Incorrect**:
  ```python
  X_trans = QuantileTransformer(output_distribution='normal').fit_transform(X)
  ```
- **Why It Leaks**: Quantile transformation maps empirical cumulative distribution functions (ECDF) to a target distribution. Fitting on test data leaks the entire empirical distribution rank structure.
- **Correct**: Fit `QuantileTransformer` on `X_train` only.

---

### **8. Principal Component Analysis (PCA) Before Splitting**
- **Incorrect**:
  ```python
  X_pca = PCA(n_components=5).fit_transform(X)
  X_train, X_test, y_train, y_test = train_test_split(X_pca, y)
  ```
- **Why It Leaks**: Principal axes and eigenvectors are orthogonalized against the covariance matrix of the full dataset, capturing the variance directions of the test set.
- **Correct**: Fit PCA on `X_train` and apply `.transform()` to `X_test`.

---

### **9. Oversampling (SMOTE / RandomOverSampler) Before Cross-Validation**
- **Incorrect**:
  ```python
  X_resampled, y_resampled = SMOTE().fit_resample(X, y)
  scores = cross_val_score(model, X_resampled, y_resampled, cv=5)
  ```
- **Why It Leaks**: Synthetic points created from test/validation folds leak into training folds. The validation set contains near-exact duplicates of training points, producing near-perfect (fraudulent) CV accuracy.
- **Correct**: Apply resampling strictly inside each training fold (e.g. using `imblearn.pipeline.Pipeline`).

---

### **10. Selecting Features or Tuning on the Test Set**
- **Incorrect**:
  ```python
  for k in [5, 10, 15]:
      X_tr_k = SelectKBest(k=k).fit_transform(X_train, y_train)
      X_te_k = SelectKBest(k=k).fit_transform(X_test, y_test)
      score = model.fit(X_tr_k, y_train).score(X_te_k, y_test)
      # Picking k based on highest test score!
  ```
- **Why It Leaks**: The test set is actively guiding model optimization and architecture selection.
- **Correct**: Use a validation set or nested $K$-Fold cross-validation on `X_train` to select $k$.
"""))

    # Markdown: Section 12 - Target Leakage
    cells.append(('markdown', """---

## 12. Target Leakage: Statistically Predictive, Operationally Invalid

**Target Leakage** occurs when a predictor variable includes information that is causally or temporally downstream of the target outcome, or information that would be unavailable at the exact moment a prediction is required in production.

### **Classic Enterprise Examples**
1. **`post_default_collection_status` predicting `default_risk`**:
   - If a customer is flagged as `"Sent to Collections"`, they have by definition already defaulted. A model will assign this feature a huge weight and score 99.9% AUC. In production, when assessing a new loan applicant, this feature will always be `"N/A"`, causing the model to collapse.
2. **`loan_approved_after_review` predicting `loan_approval`**:
   - A flag populated by a committee after an application review has been completed.
3. **`total_refund_amount` predicting `customer_churn`**:
   - High refunds occur *during* customer cancellation proceedings.

### **The Target Leakage Audit Checklist**
- [ ] **Temporal Precedence**: Does this feature exist *before* the target event occurs in real life?
- [ ] **Operational Availability**: Is this feature stored in the operational database at the millisecond the inference API is called?
- [ ] **Data Pipeline Provenance**: Is this feature updated retroactively by batch data warehousing jobs?
- [ ] **Uncanny Performance**: Does a simple model achieve an unbelievable F1 or ROC-AUC score ($> 0.98$) on an inherently noisy business problem?
"""))

    # Markdown: Section 13 - Temporal Leakage
    cells.append(('markdown', """---

## 13. Temporal Leakage: Time-Travel in Tabular Machine Learning

When tabular data contains a temporal ordering (e.g., credit transactions, customer signups, stock prices, insurance claims), **standard random train/test splitting introduces catastrophic temporal leakage**.

```text
========================================================================================
                              TEMPORAL LEAKAGE DYNAMICS
========================================================================================

INCORRECT: Random Splitting on Time-Ordered Data
[--- 2021 --- 2022 --- 2023 --- 2024 ---]  <-- Full Timeline
  Train   Test   Train   Test   Train       <-- Training uses future data to predict past!

CORRECT: Temporal Cutoff Splitting
[=========== HISTORICAL TRAIN (80%) ===========] | [=== FUTURE TEST (20%) ===]
             Jan 2021 to Oct 2023                 |     Nov 2023 to Dec 2024
                                                  ^
                                            Temporal Cutoff
========================================================================================
```

In a random split, a model trained on transactions from December 2023 is evaluated on transactions from January 2022. It learns global macroeconomic trends, inflation shocks, or seasonality that could never be known when evaluating the earlier period.
"""))

    # Code Cell: Temporal Split Demonstration
    cells.append(('code', """# ==============================================================================
# TEMPORAL SPLIT DEMONSTRATION VS RANDOM SPLIT
# ==============================================================================
# Parse signup_date to datetime
df_temp = df_raw.copy()
df_temp['signup_dt'] = pd.to_datetime(df_temp['signup_date'])

# Sort chronologically
df_temp = df_temp.sort_values(by='signup_dt').reset_index(drop=True)

# Define 80/20 temporal cutoff
split_idx = int(len(df_temp) * 0.80)
cutoff_date = df_temp.loc[split_idx, 'signup_dt']

train_temporal = df_temp.iloc[:split_idx]
test_temporal = df_temp.iloc[split_idx:]

print(f"--- TEMPORAL PARTITION PROFILE ---")
print(f"Temporal Cutoff Date : {cutoff_date.strftime('%Y-%m-%d')}")
print(f"Train Date Range     : {train_temporal['signup_dt'].min().strftime('%Y-%m-%d')} to {train_temporal['signup_dt'].max().strftime('%Y-%m-%d')} ({len(train_temporal):,} rows)")
print(f"Test Date Range      : {test_temporal['signup_dt'].min().strftime('%Y-%m-%d')} to {test_temporal['signup_dt'].max().strftime('%Y-%m-%d')} ({len(test_temporal):,} rows)")
print(f"Overlap Between Sets : {set(train_temporal['signup_dt']).intersection(set(test_temporal['signup_dt']))}")
"""))

    # Markdown: Section 14 - Duplicate Leakage
    cells.append(('markdown', """---

## 14. Duplicate Leakage: Memorization and Overfitting

When database ingestion replays events or batches, duplicate records are created. 

If exact or near-duplicate records exist in raw data prior to a random train/test split:
1. One copy lands in `X_train`.
2. The identical copy lands in `X_test`.

During evaluation, the model simply retrieves its memorized training prediction. The test metrics appear artificially stellar, but in production with genuinely new customers, performance plummets.

```python
# The Deduplication Rule:
# Deduplication must occur during Data Cleaning, BEFORE splitting!
df_clean = df_raw.drop_duplicates(keep='first').reset_index(drop=True)
```
"""))

    # Markdown: Section 15 - Automated Feature Type Identification
    cells.append(('markdown', """---

## 15. Automated Feature Type Identification

A robust preprocessing pipeline automatically separates raw columns into their architectural roles:
1. **Identifiers**: Unique tracking IDs (`customer_id`). Must be excluded from predictive features to prevent index memorization.
2. **Target**: Outcome variable (`default_risk`).
3. **Datetimes**: Timestamps (`signup_date`, `last_activity_date`). Used for temporal splitting or feature engineering, not fed raw to linear models.
4. **Numerical Features**: Continuous, discrete counts, and financial balances.
5. **Categorical Features**: Low and high cardinality strings, nominal categories, and ordinal tiers.
"""))

    # Code Cell: Feature Classification Logic
    cells.append(('code', """# ==============================================================================
# AUTOMATED FEATURE CLASSIFICATION LOGIC
# ==============================================================================
def classify_features(df, target_col, id_cols=None, datetime_cols=None):
    \"\"\"
    Categorizes dataframe features into architectural types:
    target, identifiers, datetimes, numerical, and categorical.
    \"\"\"
    id_cols = set(id_cols or [])
    datetime_cols = set(datetime_cols or [])
    
    all_cols = set(df.columns)
    feature_cols = all_cols - {target_col} - id_cols - datetime_cols
    
    num_cols = []
    cat_cols = []
    
    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(df[col]):
            num_cols.append(col)
        else:
            cat_cols.append(col)
            
    num_cols = sorted(num_cols)
    cat_cols = sorted(cat_cols)
    
    classification = {
        "Target": target_col,
        "Identifiers": sorted(list(id_cols)),
        "Datetimes": sorted(list(datetime_cols)),
        "Numerical": num_cols,
        "Categorical": cat_cols
    }
    return classification

feature_meta = classify_features(
    df=df_raw,
    target_col='default_risk',
    id_cols=['customer_id'],
    datetime_cols=['signup_date', 'last_activity_date']
)

print("--- AUTOMATED FEATURE CLASSIFICATION MANIFEST ---")
for k, v in feature_meta.items():
    if isinstance(v, list):
        print(f"{k} ({len(v)} features): {v}")
    else:
        print(f"{k}: {v}")
"""))

    return cells
