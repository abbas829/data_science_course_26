"""
part03_pipeline_construction.py
Sections 16 to 23:
- Section 16: Numerical Preprocessing Strategy (Skewed, Outlier-heavy, Standard)
- Section 17: Categorical Preprocessing Strategy (Imputation, Rare levels, OHE with ignore)
- Section 18: Custom Rare-Category Transformer (RareCategoryGrouper Scikit-Learn class)
- Section 19: ColumnTransformer Assembly
- Section 20: Feature Name Management (get_feature_names_out & inspection)
- Section 21: Preprocessing + Model Pipeline (Full Scikit-Learn Pipeline integration)
- Section 22: Baseline Model (Minimal preprocessing, evaluation metrics)
- Section 23: Advanced Preprocessing Model (Full pipeline vs Baseline comparison)
"""

def get_cells():
    cells = []

    # Markdown: Section 16 - Numerical Preprocessing Strategy
    cells.append(('markdown', """---

## 16. Numerical Preprocessing Strategy

Different numerical features possess distinct statistical distributions, scales, and outlier profiles. Applying a single generic transformation across all numeric columns is a novice anti-pattern.

We segment our numerical features into three specialized sub-pipelines:

| Sub-Pipeline | Target Characteristics | Imputation Strategy | Non-linear Transformation | Scaling Method | Feature Examples |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Skewed Positive** | Heavy right skew (Skewness $> 1.0$), strictly non-negative values. | `SimpleImputer(strategy='median')` | `FunctionTransformer(np.log1p)` | `StandardScaler()` | `annual_income`, `debt`, `loan_amount`, `avg_transaction_value` |
| **Outlier-Heavy** | Features with significant tail variance and potential high-leverage outliers. | `SimpleImputer(strategy='median')` | None (preserve linear scale) | `RobustScaler(quantile_range=(25.0, 75.0))` | `monthly_spend`, `account_balance`, `support_calls` |
| **Standard Numeric** | Symmetrical or bounded continuous features with near-normal distributions. | `SimpleImputer(strategy='median')` | None | `StandardScaler()` | `age`, `credit_score`, `employment_years`, `account_age_months`, `num_transactions`, `discount_rate`, `customer_satisfaction` |

### **The Rationale for `log1p` vs `log`**
The natural logarithm $\\ln(x)$ is undefined at $x = 0$ (tends to $-\\infty$). Financial features like `debt` and `account_balance` frequently contain exact zeroes (e.g., debt-free individuals). 

The transformation $\\log(1 + x)$ (`np.log1p`):
1. Maps $0 \\mapsto 0$ since $\\ln(1 + 0) = 0$.
2. Is strictly monotonic for $x \\ge 0$.
3. Compresses extreme upper-tail outliers while maintaining continuous invertibility via $\\exp(x) - 1$ (`np.expm1`).
"""))

    # Markdown: Section 17 - Categorical Preprocessing Strategy
    cells.append(('markdown', """---

## 17. Categorical Preprocessing Strategy

Categorical features in real-world tabular data present two primary failure modes:
1. **High Cardinality & Rare Levels**: A categorical feature like `city` may have hundreds of unique categories, with the top 5 containing $90\\%$ of the data and dozens of tiny levels containing 1 or 2 records. Without grouping, One-Hot Encoding blows up dimensionality, causes severe sparsity, and leads to variance explosion.
2. **Unseen Production Categories**: In production, new customers will register from cities never encountered in the training set. If the encoder raises a `ValueError`, the real-time inference service crashes.

### **The Production Categorical Pipeline Pattern**
```text
Categorical Feature -> SimpleImputer(strategy='most_frequent') 
                    -> RareCategoryGrouper(min_frequency=0.01, other_label='Other') 
                    -> OneHotEncoder(handle_unknown='ignore', sparse_output=False)
```

Setting `handle_unknown='ignore'` guarantees that any category not observed during training is encoded as an all-zero vector rather than throwing an exception.
"""))

    # Markdown: Section 18 - Custom Rare-Category Transformer
    cells.append(('markdown', """---

## 18. Custom Rare-Category Transformer: `RareCategoryGrouper`

To maintain rigorous pipeline encapsulation, we implement `RareCategoryGrouper` as a compliant Scikit-Learn transformer.

### **Requirements of Scikit-Learn API Compliance**
1. Inherit from `sklearn.base.BaseEstimator` and `sklearn.base.TransformerMixin`.
2. Do not use `*args` or `**kwargs` in `__init__`; specify all parameters explicitly with default values.
3. In `fit(X, y=None)`:
   - Learn the frequent category vocabulary strictly from `X`.
   - Store learned state in attributes ending with an underscore (`frequent_categories_`, `feature_names_in_`).
   - Return `self`.
4. In `transform(X)`:
   - Apply the learned vocabulary without modifying input data in-place.
   - Map non-frequent and unseen categories to `other_label`.
5. Implement `get_feature_names_out(input_features=None)` to support downstream pipeline feature tracking.
"""))

    # Code Cell: Custom Transformer Definition
    cells.append(('code', """# ==============================================================================
# CUSTOM PRODUCTION TRANSFORMER: RareCategoryGrouper
# ==============================================================================
class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    \"\"\"
    Scikit-learn compatible transformer that pools rare categorical levels
    into a designated 'Other' bucket based on a minimum training frequency threshold.
    \"\"\"
    def __init__(self, min_frequency=0.01, other_label='Other'):
        self.min_frequency = min_frequency
        self.other_label = other_label
        self.frequent_categories_ = {}
        self.feature_names_in_ = None

    def fit(self, X, y=None):
        \"\"\"Learn frequent categories for each column strictly on training data.\"\"\"
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.array(X.columns, dtype=object)
            cols = list(X.columns)
            X_mat = X.values
        else:
            X_mat = np.asarray(X, dtype=object)
            cols = [f"cat_{i}" for i in range(X_mat.shape[1])]
            self.feature_names_in_ = np.array(cols, dtype=object)
            
        for j, col in enumerate(cols):
            series = pd.Series(X_mat[:, j]).dropna().astype(str)
            counts = series.value_counts(normalize=True)
            frequent = set(counts[counts >= self.min_frequency].index)
            self.frequent_categories_[j] = frequent
            self.frequent_categories_[col] = frequent
                
        return self

    def transform(self, X):
        \"\"\"Map rare and unseen categories to other_label.\"\"\"
        if isinstance(X, pd.DataFrame):
            X_mat = X.values
            cols = list(X.columns)
        else:
            X_mat = np.asarray(X, dtype=object)
            cols = list(self.feature_names_in_)
            
        out = np.empty_like(X_mat, dtype=object)
        for j in range(X_mat.shape[1]):
            frequent = self.frequent_categories_.get(j, set())
            col_data = np.asarray(X_mat[:, j], dtype=object).astype(str)
            out[:, j] = np.where(np.isin(col_data, list(frequent)), col_data, self.other_label)
        return pd.DataFrame(out, columns=cols)

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return self.feature_names_in_

import builtins
builtins.RareCategoryGrouper = RareCategoryGrouper

# Unit Test Custom Transformer
sample_data = pd.DataFrame({
    'city': ['NYC', 'NYC', 'NYC', 'NYC', 'LA', 'LA', 'SmallTown1', 'SmallTown2']
})
grouper_test = RareCategoryGrouper(min_frequency=0.25, other_label='Other')
grouper_test.fit(sample_data)
transformed_sample = grouper_test.transform(pd.DataFrame({'city': ['NYC', 'LA', 'UnseenTown', 'SmallTown1']}))

print("--- RARE CATEGORY GROUPER UNIT TEST ---")
print(f"Fitted Frequent Categories: {grouper_test.frequent_categories_['city']}")
print(f"Transformed Result:\\n{transformed_sample.values.ravel()}")
"""))

    # Markdown: Section 19 - ColumnTransformer Assembly
    cells.append(('markdown', """---

## 19. Assembling the Enterprise `ColumnTransformer`

With our specialized sub-pipelines defined, we construct the master `ColumnTransformer`.

```text
========================================================================================
                          COLUMN TRANSFORMER TOPOLOGY
========================================================================================
 Input Features
      │
      ├─ [annual_income, debt, loan_amount, avg_tx_val] ──> [num_skewed_pipeline] ──> (4 cols)
      │                                                     (Impute -> log1p -> StandardScaler)
      │
      ├─ [monthly_spend, account_balance, support_calls] ──> [num_robust_pipeline] ──> (3 cols)
      │                                                     (Impute -> RobustScaler)
      │
      ├─ [age, credit_score, emp_years, ... (7 cols)]   ──> [num_standard_pipeline] ──> (7 cols)
      │                                                     (Impute -> StandardScaler)
      │
      └─ [gender, education, emp_type, city, ... (7)]   ──> [cat_pipeline] ──────────> (K cols)
                                                            (Impute -> RareGroup -> OneHotEncoder)
      │
      ▼
 Horizontal Concatenation Matrix [N x (14 + K)]
========================================================================================
```
"""))

    # Code Cell: ColumnTransformer Construction
    cells.append(('code', """# ==============================================================================
# HETEROGENEOUS COLUMN TRANSFORMER CONSTRUCTION
# ==============================================================================
# 1. Feature Subsets
features_skewed = ['annual_income', 'debt', 'loan_amount', 'avg_transaction_value']
features_robust = ['monthly_spend', 'account_balance', 'support_calls']
features_standard = [
    'age', 'credit_score', 'employment_years', 'account_age_months',
    'num_transactions', 'discount_rate', 'customer_satisfaction'
]
features_categorical = [
    'gender', 'education', 'employment_type', 'city',
    'customer_segment', 'preferred_channel', 'device_type'
]

# 2. Sub-Pipelines
pipe_num_skewed = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('log1p', FunctionTransformer(np.log1p, validate=True, feature_names_out='one-to-one')),
    ('scaler', StandardScaler())
])

pipe_num_robust = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', RobustScaler())
])

pipe_num_standard = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

pipe_categorical = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent').set_output(transform='pandas')),
    ('rare_grouper', RareCategoryGrouper(min_frequency=0.01, other_label='Other')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

# 3. Master Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num_skew', pipe_num_skewed, features_skewed),
        ('num_rob', pipe_num_robust, features_robust),
        ('num_std', pipe_num_standard, features_standard),
        ('cat', pipe_categorical, features_categorical)
    ],
    remainder='drop',
    verbose_feature_names_out=False
)

print("Master ColumnTransformer Initialized:")
print(preprocessor)
"""))

    # Markdown: Section 20 - Feature Name Management
    cells.append(('markdown', """---

## 20. Feature Name Management: Tracking Post-Transformation Lineage

In machine learning, transforming a matrix often causes loss of column names. When debugging, calculating SHAP values, inspecting feature importances, or logging pipeline metadata, you **must preserve human-interpretable feature names**.

Scikit-Learn provides `get_feature_names_out()`. By setting `verbose_feature_names_out=False` on the `ColumnTransformer`, we retain clean, standardized output column names.
"""))

    # Markdown: Section 21 - Preprocessing + Model Pipeline
    cells.append(('markdown', """---

## 21. Preprocessing + Model Pipeline

We now bind the `preprocessor` and a classification estimator into a unified Scikit-Learn `Pipeline`.

```python
model_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=42))
])
```

### **Why Encapsulating the Estimator Inside the Pipeline is Mandatory**
1. **Zero Preprocessing Leakage**: When invoking `fit(X_train, y_train)`, the preprocessor fits exclusively on `X_train`.
2. **Deterministic Inference**: Calling `predict(X_test)` triggers `preprocessor.transform(X_test)` using parameters learned during training, and immediately routes the transformed matrix into `classifier.predict()`.
3. **Serialization Portability**: Saving `model_pipeline` with `joblib` produces a single serialized artifact containing both data transformations and model coefficients.
"""))

    # Markdown: Section 22 - Baseline Model Construction
    cells.append(('markdown', """---

## 22. Baseline Model Construction

Before demonstrating complex pipelines, we establish an **empirical baseline**. The baseline uses simple median imputation on all numerical features, basic One-Hot Encoding on categorical features without rare category handling, and standard scaling.

We will measure:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
"""))

    # Code Cell: Splitting and Baseline Model Execution
    cells.append(('code', """# ==============================================================================
# DATA SPLITTING & BASELINE MODEL EXECUTION
# ==============================================================================
# 1. Clean Duplicates Prior to Splitting (Cleaning Gate)
df_dedup = df_raw.drop_duplicates(keep='first').reset_index(drop=True)
print(f"Rows before deduplication: {len(df_raw):,} | Rows after: {len(df_dedup):,}")

# Clean domain boundaries
df_dedup['age'] = np.where((df_dedup['age'] < 18) | (df_dedup['age'] > 100), np.nan, df_dedup['age'])
df_dedup['credit_score'] = np.where((df_dedup['credit_score'] < 300) | (df_dedup['credit_score'] > 850), np.nan, df_dedup['credit_score'])
df_dedup['annual_income'] = np.where(df_dedup['annual_income'] < 0, np.nan, df_dedup['annual_income'])

# 2. Train / Test Split (Strictly 80/20 Stratified on default_risk)
all_feature_cols = features_skewed + features_robust + features_standard + features_categorical
X = df_dedup[all_feature_cols]
y = df_dedup['default_risk']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=RANDOM_STATE
)

print(f"Data Split Successfully:")
print(f"  * X_train: {X_train.shape[0]:,} rows x {X_train.shape[1]} columns")
print(f"  * X_test : {X_test.shape[0]:,} rows x {X_test.shape[1]} columns")
print(f"  * Train Default Rate: {y_train.mean():.4f} | Test Default Rate: {y_test.mean():.4f}")

# 3. Simple Baseline Preprocessor
all_num_cols = features_skewed + features_robust + features_standard
pipe_base_num = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
pipe_base_cat = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

baseline_preprocessor = ColumnTransformer(
    transformers=[
        ('num', pipe_base_num, all_num_cols),
        ('cat', pipe_base_cat, features_categorical)
    ]
)

baseline_pipeline = Pipeline([
    ('preprocessor', baseline_preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

# Train Baseline
t0 = time.time()
baseline_pipeline.fit(X_train, y_train)
t_base = time.time() - t0

# Predict Baseline
y_pred_base = baseline_pipeline.predict(X_test)
y_prob_base = baseline_pipeline.predict_proba(X_test)[:, 1]

metrics_baseline = {
    "Model": "Baseline (Simple Impute + OHE + LogReg)",
    "FitTime_sec": t_base,
    "Accuracy": accuracy_score(y_test, y_pred_base),
    "Precision": precision_score(y_test, y_pred_base, zero_division=0),
    "Recall": recall_score(y_test, y_pred_base),
    "F1": f1_score(y_test, y_pred_base),
    "ROC_AUC": roc_auc_score(y_test, y_prob_base)
}

print("\\n--- BASELINE MODEL PERFORMANCE ON TEST SET ---")
for k, v in metrics_baseline.items():
    if isinstance(v, float):
        print(f"  {k:15s}: {v:.4f}")
    else:
        print(f"  {k:15s}: {v}")
"""))

    # Markdown: Section 23 - Advanced Preprocessing Model
    cells.append(('markdown', """---

## 23. Advanced Preprocessing Model

We now train our advanced, heterogeneous architecture:
- Non-linear `log1p` transformation on heavy-tailed financial features (`annual_income`, `debt`, `loan_amount`, `avg_transaction_value`).
- Robust interquartile scaling on outlier-heavy features (`monthly_spend`, `account_balance`, `support_calls`).
- Standard scaling on near-normal features.
- Custom `RareCategoryGrouper` pooling rare categorical tail levels ($< 1\\%$) into `'Other'`, stabilizing one-hot dimensionality.
- Identical `LogisticRegression` estimator to ensure a fair comparison.
"""))

    # Code Cell: Advanced Model Execution & Feature Names Inspection
    cells.append(('code', """# ==============================================================================
# ADVANCED PREPROCESSING PIPELINE EXECUTION & FEATURE NAME INSPECTION
# ==============================================================================
advanced_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

# Train Advanced Pipeline
t0 = time.time()
advanced_pipeline.fit(X_train, y_train)
t_adv = time.time() - t0

# Feature Names Extraction
fitted_prep = advanced_pipeline.named_steps['preprocessor']
feature_names = fitted_prep.get_feature_names_out()

# Predict Advanced Pipeline
y_pred_adv = advanced_pipeline.predict(X_test)
y_prob_adv = advanced_pipeline.predict_proba(X_test)[:, 1]

metrics_advanced = {
    "Model": "Advanced (Skew+Robust+RareGroup+LogReg)",
    "FitTime_sec": t_adv,
    "Accuracy": accuracy_score(y_test, y_pred_adv),
    "Precision": precision_score(y_test, y_pred_adv, zero_division=0),
    "Recall": recall_score(y_test, y_pred_adv),
    "F1": f1_score(y_test, y_pred_adv),
    "ROC_AUC": roc_auc_score(y_test, y_prob_adv)
}

comparison_df = pd.DataFrame([metrics_baseline, metrics_advanced])

print("--- MODEL ARCHITECTURE COMPARISON ---")
print(comparison_df.to_string(index=False))

print(f"\\nTotal Post-Transformation Features Generated: {len(feature_names)}")
print("Sample Transformed Features:")
print(feature_names[:15])
"""))

    return cells
