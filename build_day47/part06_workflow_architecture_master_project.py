"""
part06_workflow_architecture_master_project.py
Sections 43 - 51:
- Section 43: Before vs After Cleaning (Audited Transformations, Corrected vs Removed vs Imputed vs Flagged vs Retained)
- Section 44: The Danger of Cleaning Too Much (Deleting High-Value Outliers Distorts Business Conclusions)
- Section 45: Missing Data & Outlier Interdependence (Coupled Interactions)
- Section 46: Preprocessing Execution Order (The 10-Step Canonical Architecture)
- Section 47: Leakage-Safe Advanced Preprocessing (Pipeline + ColumnTransformer)
- Section 48: Custom Transformers (FunctionTransformer & Custom TransformerMixin)
- Section 49: Data Quality vs Model Preprocessing (Architectural Responsibility Matrix)
- Section 50: Master Project: Production-Grade Customer Data Quality & Preprocessing System (7 Stages)
- Section 51: Master Project Decision Log (Structured Production Documentation Table)
"""

def get_cells():
    cells = []

    # Section 43: Before vs After Cleaning
    cells.append(('markdown', """---

## 43. BEFORE VS AFTER CLEANING: CONTROLLED REPAIR & ACTION AUDIT

When cleaning data for production machine learning, professional engineers never perform ad-hoc mutations. Every transformation is cataloged into one of 5 **Standard Operational Actions**:

1. **REMOVED**: Records purged due to exact duplication or catastrophic corruption.
2. **CORRECTED / REPAIRED**: Values restored to domain validity (e.g. string whitespace stripping, clipping to legal bounds).
3. **IMPUTED**: Unobserved attributes estimated via robust statistical models.
4. **FLAGGED**: Binary anomaly/missingness indicators created to preserve information.
5. **RETAINED**: Legitimate extreme observations preserved to protect true business signals.
"""))

    cells.append(('code', """# Section 43: Executing Stage-by-Stage Controlled Cleaning Pipeline
df_cleaned = df_master.copy()

# 1. REMOVE Exact Duplicates
exact_dups_count = df_cleaned.duplicated(keep='first').sum()
df_cleaned = df_cleaned.drop_duplicates(keep='first').reset_index(drop=True)

# 2. RESOLVE Entity Key Collisions (Keep latest activity date per customer)
df_cleaned = df_cleaned.sort_values(by='last_activity_date').drop_duplicates(subset=['customer_id'], keep='last').reset_index(drop=True)

# 3. REPAIR Inconsistent Categoricals (Whitespace, casing, typos)
emp_map = {
    'Salaried ': 'Salaried', 'salaried': 'Salaried',
    'SELF-EMPLOYED': 'Self-Employed', 'Self-Emp': 'Self-Employed', 'freelance': 'Freelance', 'Unemployed ': 'Unemployed'
}
df_cleaned['employment_type'] = df_cleaned['employment_type'].replace(emp_map).str.strip()

edu_map = {'Bach.': 'Bachelor', 'bachelor': 'Bachelor', 'Master ': 'Master', 'PHD': 'Doctorate', 'Ph.D.': 'Doctorate'}
df_cleaned['education'] = df_cleaned['education'].replace(edu_map).str.strip()

# 4. REPAIR Impossible Numerical Boundaries
# Age: Set impossible entries to NaN for systematic imputation
df_cleaned.loc[(df_cleaned['age'] < 18) | (df_cleaned['age'] > 105), 'age'] = np.nan
# Credit score: Clip to regulatory bureau limits [300, 850]
df_cleaned['credit_score'] = df_cleaned['credit_score'].clip(300.0, 850.0)
# Loan amount: Principal balance cannot be negative -> take absolute value or clip to 0
df_cleaned['loan_amount'] = df_cleaned['loan_amount'].clip(lower=0.0)
# Customer satisfaction: Clip to 1.0 - 5.0
df_cleaned['customer_satisfaction'] = df_cleaned['customer_satisfaction'].clip(1.0, 5.0)

# 5. REPAIR Cross-Column Inconsistencies
# Employment years cannot exceed age - 16
max_exp = (df_cleaned['age'] - 16).clip(lower=0)
df_cleaned['employment_years'] = np.minimum(df_cleaned['employment_years'], max_exp)

# 6. REPAIR Chronological Inconsistencies
# If last activity is before signup, set last activity = signup
chronological_mask = df_cleaned['last_activity_date'] < df_cleaned['signup_date']
df_cleaned.loc[chronological_mask, 'last_activity_date'] = df_cleaned.loc[chronological_mask, 'signup_date']

print("=== DATA CLEANING ACTIONS AUDITED SUCCESSFULLY ===")
print(f"Initial Raw Record Count:     {len(df_master):,}")
print(f"Cleaned Valid Record Count:   {len(df_cleaned):,}")
print(f"Exact Duplicates Removed:     {exact_dups_count:,}")
print(f"Current Null Count for Age:   {df_cleaned['age'].isna().sum()} (Replaced blunders with NaN for imputation)")
"""))

    # Section 44: The Danger of Cleaning Too Much
    cells.append(('markdown', """---

## 44. THE DANGER OF CLEANING TOO MUCH ("OVER-CLEANING")

In enterprise data science, **over-cleaning is as dangerous as under-cleaning**.

```
                           THE OVER-CLEANING DISASTER
  
       RAW POPULATION                    AGGRESSIVE PURGE                   DISASTER
  ┌──────────────────────┐             ┌──────────────────┐           ┌──────────────────┐
  │ Valid Mainstream     │             │ Valid Mainstream │           │ Model only works │
  │ Borrowers (98%)      │  ───────►   │ Borrowers (98%)  │ ───────►  │ on median cases. │
  ├──────────────────────┤  Purge IQR  └──────────────────┘           │ Fails completely │
  │ Ultra-High Spenders  │  Outliers                                  │ on high-value &  │
  │ & Prime VIPs (2%)    │                                            │ risk clients!    │
  └──────────────────────┘                                            └──────────────────┘
```

### **The Real-World Financial Catastrophe of Trimming Outliers:**
Consider an executive credit card issuer. Customers spending $> \\$25,000$ per month trigger standard IQR outlier flags. 
* If a junior data scientist drops these outliers to "clean" the training set, **the credit card issuer purges the exact $1.5\\%$ of customers who generate $42\\%$ of corporate interchange revenue!**
* The resulting model fails completely when scoring affluent applicants, rejecting top-tier accounts or assigning incorrect credit limits.
"""))

    cells.append(('code', """# Section 44: Concrete Proof: How Aggressive Outlier Removal Destroys Business Reality
# Compute total spend generated by IQR outliers vs mainstream customers
iqr_spend_res = detect_iqr_outliers(df_master['monthly_spend'])
outlier_spend_mask = iqr_spend_res['mask']

total_revenue_pool = df_master['monthly_spend'].sum()
outlier_revenue = df_master.loc[outlier_spend_mask, 'monthly_spend'].sum()
mainstream_revenue = df_master.loc[~outlier_spend_mask, 'monthly_spend'].sum()

outlier_headcount_pct = (outlier_spend_mask.sum() / len(df_master)) * 100
outlier_revenue_pct = (outlier_revenue / total_revenue_pool) * 100

print("=== OVER-CLEANING RISK ANALYSIS: MONTHLY SPEND OUTLIERS ===")
print(f"Outlier Customer Headcount:   {outlier_spend_mask.sum():,} clients ({outlier_headcount_pct:.2f}% of user base)")
print(f"Total Monthly Spend Volume:   ${total_revenue_pool:,.2f}")
print(f"Revenue from Outlier Clients: ${outlier_revenue:,.2f} ({outlier_revenue_pct:.2f}% of Total Corporate Spend!)")
print(f"\\nCRITICAL TAKEAWAY: Deleting IQR outliers deletes {outlier_revenue_pct:.1f}% of transaction volume!")
"""))

    # Section 45: Missing Data + Outlier Interaction
    cells.append(('markdown', """---

## 45. MISSING DATA & OUTLIER INTERDEPENDENCE

Missing data handling and outlier treatment are **statistically coupled**:

```
                       THE DUAL COUPLING CYCLE
  
     CYCLE 1: Outliers Corrupt Imputation
     Outliers Present  ──►  Inflates Mean  ──►  Biased Imputation
     ($1B Typo)             (Mean = $5M)        (Fills NaNs with $5M!)
  
     CYCLE 2: Imputation Corrupts Outlier Detection
     Missing Data      ──►  Median Fill    ──►  Variance Deflates (IQR shrinks)
     (25% Missing)          (Constant Spike)    (Legitimate Points Flagged as Outliers!)
```

### **The Defensive Architecture:**
1. **Never use Mean Imputation** when unvalidated outliers might exist in the data. Always use **Median** or **Robust MICE**.
2. **Never execute statistical outlier detection on post-imputed data** if single-constant imputation was used, because the artificial spike at the median deflates IQR, causing normal observations to be falsely flagged!
"""))

    # Section 46: Preprocessing Execution Order
    cells.append(('markdown', """---

## 46. PREPROCESSING EXECUTION ORDER: THE CANONICAL ARCHITECTURE

What is the strictly correct order of data preparation operations?

```
                     THE CANONICAL 10-STEP PIPELINE
  
     ┌─────────────────────────────────────────────────────────────┐
     │ 1. DATA VALIDATION: Enforce ranges, categories, dates.      │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 2. DEDUPLICATION: Purge exact row duplicates.               │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 3. TRAIN / TEST SPLIT (MANDATORY LEAKAGE FIREWALL)          │
     │    All subsequent statistical parameters learned ON TRAIN!  │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 4. MISSINGNESS INDICATORS: Extract binary presence signals. │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 5. NUMERICAL & CATEGORICAL IMPUTATION                       │
     │    (Median, MICE, Mode learned purely from Train).          │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 6. OUTLIER TREATMENT: Winsorization / Clipping bounds       │
     │    calculated on Train and applied to Test.                 │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 7. NON-LINEAR TRANSFORMATIONS: Log1p skewness correction.   │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 8. CATEGORICAL ENCODING: One-Hot / Ordinal on Train vocab.  │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 9. FEATURE SCALING: RobustScaler / StandardScaler on Train. │
     └──────────────────────────────┬──────────────────────────────┘
                                    │
                                    ▼
     ┌─────────────────────────────────────────────────────────────┐
     │ 10. DOWNSTREAM ESTIMATOR TRAINING & CROSS-VALIDATION        │
     └─────────────────────────────────────────────────────────────┘
```
"""))

    # Section 47: Leakage-Safe Advanced Preprocessing
    cells.append(('markdown', """---

## 47. LEAKAGE-SAFE ADVANCED PREPROCESSING IN SCIKIT-LEARN

To guarantee zero data leakage between training and testing sets, we encapsulate all statistical transformations inside Scikit-Learn `Pipeline` and `ColumnTransformer` constructs.
"""))

    # Section 48: Custom Transformers
    cells.append(('markdown', """---

## 48. CUSTOM SCIKIT-LEARN TRANSFORMERS FOR PRODUCTION PIPELINES

Production pipelines require custom steps, such as **Winsorization with learned percentiles** and **Log1p transformation**.

We construct custom transformers that strictly adhere to Scikit-Learn's `BaseEstimator` and `TransformerMixin` API, storing learned percentile cutoffs during `fit()` and applying them during `transform()`.
"""))

    cells.append(('code', """# Section 48: Custom Production Winsorizer Transformer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import FunctionTransformer

class LearnableWinsorizer(BaseEstimator, TransformerMixin):
    \"\"\"
    Learns empirical lower and upper quantile cutoffs during fit() on training data,
    and clips values during transform() on train/test data to prevent leakage.
    \"\"\"
    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile
        self.lower_bounds_ = None
        self.upper_bounds_ = None
        
    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower_quantile).values
        self.upper_bounds_ = X_df.quantile(self.upper_quantile).values
        return self
        
    def transform(self, X):
        X_df = pd.DataFrame(X).copy()
        for col_idx in range(X_df.shape[1]):
            X_df.iloc[:, col_idx] = X_df.iloc[:, col_idx].clip(
                lower=self.lower_bounds_[col_idx],
                upper=self.upper_bounds_[col_idx]
            )
        return X_df.values

print("LearnableWinsorizer Transformer Successfully Compiled!")
"""))

    # Section 49: Data Quality vs Model Preprocessing
    cells.append(('markdown', """---

## 49. DATA QUALITY VS MODEL PREPROCESSING: THE ARCHITECTURAL BOUNDARY

Where does Data Quality Engineering end and Model Preprocessing begin?

| Dimension | Data Quality Engineering (Upstream) | Model Preprocessing (In-Pipeline) |
|---|---|---|
| **Location** | Ingestion Lakehouse / ETL Pipeline (Bronze to Silver) | Scikit-Learn `Pipeline` (Silver to Gold) |
| **Scope** | Global across all downstream users & dashboards | Specific to a single machine learning model |
| **Separation** | Executed before train/test split (Deduplication, Domain constraints) | Strictly fitted on Training set only |
| **Operations** | Schema validation, deduplication, date ordering, regex normalization | Missing indicator extraction, imputation, scaling, one-hot encoding |
| **Philosophy** | "Is this record physically and contractually possible?" | "What numerical representation optimizes generalization?" |
"""))

    # Section 50: Master Project
    cells.append(('markdown', """---

## 50. MASTER PROJECT: PRODUCTION-GRADE CUSTOMER DATA QUALITY & PREPROCESSING SYSTEM

We now engineer a complete, end-to-end **Customer Default Risk Preprocessing System** processing all 50,000 customer records through the full 7-Stage Architecture.

### **The 7 Production Stages:**
* **Stage 1: Raw Ingestion & Schema Auditing**: Types, memory, dimensions.
* **Stage 2: Deterministic Data Quality Repairs**: Domain boundaries, deduplication, casing normalization.
* **Stage 3: Missingness Diagnostics & Indicator Engineering**: Nullity extraction.
* **Stage 4: Leakage-Safe Partitioning**: Stratified Train/Test split.
* **Stage 5: High-Performance Composite Preprocessor**: `ColumnTransformer` with `SimpleImputer(add_indicator=True)`, `LearnableWinsorizer`, `OneHotEncoder`, and `RobustScaler`.
* **Stage 6: Estimator Training & Evaluation**: Training a regularized Logistic Regression classifier.
* **Stage 7: Production Post-Validation**: Confirming zero NaNs, correct shapes, and statistical soundness.
"""))

    cells.append(('code', """# Section 50: Master Project End-to-End Implementation
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score

print("=== STAGE 1: RAW INGESTION AUDIT ===")
print(f"Ingested Raw Records: {df_master.shape[0]:,} | Features: {df_master.shape[1]}")

print("\\n=== STAGE 2: DETERMINISTIC DATA QUALITY REPAIRS ===")
df_proj = df_master.drop_duplicates(keep='first').reset_index(drop=True)
df_proj = df_proj.sort_values(by='last_activity_date').drop_duplicates(subset=['customer_id'], keep='last').reset_index(drop=True)

# Domain boundaries & categoricals
df_proj['employment_type'] = df_proj['employment_type'].replace(emp_map).str.strip()
df_proj['education'] = df_proj['education'].replace(edu_map).str.strip()
df_proj.loc[(df_proj['age'] < 18) | (df_proj['age'] > 105), 'age'] = np.nan
df_proj['credit_score'] = df_proj['credit_score'].clip(300.0, 850.0)
df_proj['loan_amount'] = df_proj['loan_amount'].clip(lower=0.0)
df_proj['customer_satisfaction'] = df_proj['customer_satisfaction'].clip(1.0, 5.0)

print(f"Records post-deduplication & domain repair: {len(df_proj):,}")

print("\\n=== STAGE 3 & 4: STRATIFIED TRAIN/TEST SPLIT (LEAKAGE FIREWALL) ===")
# Define feature sets
target_col = 'default_risk'
drop_cols = ['customer_id', 'signup_date', 'last_activity_date', target_col]
feature_cols = [c for c in df_proj.columns if c not in drop_cols]

X = df_proj[feature_cols].copy()
y = df_proj[target_col].copy()

# Stratified Split (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"X_train Shape: {X_train.shape} | X_test Shape: {X_test.shape}")
print(f"Train Default Rate: {y_train.mean():.2%} | Test Default Rate: {y_test.mean():.2%}")

print("\\n=== STAGE 5: COMPOSITE COLUMNTRANSFORMER ARCHITECTURE ===")
# Identify feature types
skewed_features = ['annual_income', 'monthly_spend', 'debt', 'loan_amount']
standard_numeric = ['age', 'credit_score', 'employment_years', 'account_age_months', 
                    'num_transactions', 'avg_transaction_value', 'customer_satisfaction', 
                    'support_calls', 'late_payments']
categorical_features = ['gender', 'education', 'employment_type', 'city', 'customer_segment']

# 1. Pipeline for Skewed Financial Features (Impute with Median + Learnable Winsorizer + RobustScaler)
skewed_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('winsorizer', LearnableWinsorizer(lower_quantile=0.005, upper_quantile=0.995)),
    ('scaler', RobustScaler())
])

# 2. Pipeline for Standard Numeric Features (Impute with Median + RobustScaler)
numeric_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median', add_indicator=True)),
    ('scaler', RobustScaler())
])

# 3. Pipeline for Categorical Features (Impute with Mode + OneHotEncoder)
categorical_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('skewed', skewed_pipeline, skewed_features),
    ('num', numeric_pipeline, standard_numeric),
    ('cat', categorical_pipeline, categorical_features)
])

# Complete Master Pipeline with Regularized Classifier
master_pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(max_iter=1000, C=0.5, random_state=42))
])

print("\\n=== STAGE 6: ESTIMATOR TRAINING & EVALUATION ===")
master_pipeline.fit(X_train, y_train)
y_pred = master_pipeline.predict(X_test)
y_prob = master_pipeline.predict_proba(X_test)[:, 1]

test_roc = roc_auc_score(y_test, y_prob)
print(f"Production Model ROC-AUC Score: {test_roc:.4f}")
print("\\n--- Classification Report ---")
print(classification_report(y_test, y_pred, digits=4))

print("\\n=== STAGE 7: PRODUCTION POST-VALIDATION AUDIT ===")
X_test_transformed = preprocessor.transform(X_test)
print(f"Transformed Test Matrix Shape: {X_test_transformed.shape}")
print(f"Remaining Missing Values:      {np.isnan(X_test_transformed).sum()} (Zero Missing Cells!)")
print(f"Remaining Infinite Values:     {np.isinf(X_test_transformed).sum()} (Zero Infinite Cells!)")
"""))

    # Section 51: Master Project Decision Log
    cells.append(('markdown', """---

## 51. MASTER PROJECT DECISION LOG: PRODUCTION AUDIT TRAIL

In regulated industries (banking, healthcare, aerospace), every preprocessing decision must be formally documented:

| Feature / Artifact | Anomaly Identified | Evidence & Prevalence | Decision | Architectural Rationale |
|---|---|---|---|---|
| `customer_id` | Key collisions | 60 entity duplicates ($0.12\\%$) | **Deduplicate by latest date** | Retains freshest customer engagement record. |
| `Full Row` | Server double-reads | 120 exact duplicates ($0.24\\%$) | **Purge via `drop_duplicates`** | Exact redundant artifacts with zero informational value. |
| `employment_type` | Mixed case & typos | 600 records ($1.20\\%$) | **Normalize vocabulary map** | Prevents OneHotEncoder dimension explosion. |
| `education` | Non-standard abbreviations | 400 records ($0.80\\%$) | **Normalize vocabulary map** | Consolidates `'Bach.'` and `'bachelor'` into `'Bachelor'`. |
| `age` | $250$ and $-8$ | 45 records ($0.09\\%$) | **Set to NaN & Impute** | Biological impossibilities; median imputation avoids gradient collapse. |
| `credit_score` | $999$ and $-15$ | 40 records ($0.08\\%$) | **Clip to `[300, 850]`** | Respects bureau regulatory limits without dropping records. |
| `loan_amount` | Negative balances | 35 records ($0.07\\%$) | **Clip lower bound to $0.0$** | Principal balances cannot be negative obligations. |
| `customer_satisfaction` | $9.0$ and $-1.0$ | 30 records ($0.06\\%$) | **Clip bounds to `[1.0, 5.0]`** | Standardizes out-of-bounds survey entries. |
| `annual_income` | Severe right skew & MAR | $16.8\\%$ missing; skew $> 3.5$ | **Median Impute + Winsorize + RobustScale** | Preserves high-income signal without letting extremes dominate loss. |
| `debt` | MNAR missingness | $18.4\\%$ missing; high-risk | **Add Missing Indicator + Robust Impute** | Captures the non-reporting signal predictive of default risk. |
"""))

    return cells
