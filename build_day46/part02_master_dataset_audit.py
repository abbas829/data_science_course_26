"""
part02_master_dataset_audit.py - Sections 13 to 18
Master Preprocessing Dataset (32,000 rows, 21 columns), Data Audit Before Preprocessing,
preprocessing_requirements() Auditor, Target & Feature Separation, Feature Type Taxonomy,
Identifiers & Customer IDs, High-Cardinality Categorical Features.
"""

def get_cells():
    cells = []

    # Section 13: Master Preprocessing Dataset
    cells.append(('markdown', """## 13. The Master Preprocessing Dataset: Credit Default Risk

To master real-world preprocessing, we require a dataset that mirrors the authentic friction encountered in production enterprise environments:
* **Size**: 32,000 customer application records (exceeding the 30,000 row requirement).
* **Target Variable**: `target_default` (Binary: 1 = Loan Defaulted, 0 = Paid in Full), with realistic ~16.5% class imbalance.
* **Realistic Signal Generation**: Grounded in financial underwriting logic via a logistic link function:
  $$\\text{logit}(p) = \\beta_0 + \\beta_{\\text{score}} \\cdot \\text{credit_score} + \\beta_{\\text{dti}} \\cdot \\text{debt_ratio} + \\beta_{\\text{util}} \\cdot \\text{credit_utilization} + \\beta_{\\text{prev}} \\cdot \\text{has_previous_default} + \\dots$$
* **Authentic Data Quality Flaws**:
  1. **Missing Data**: Incomplete income verification, unrecorded employment years, missing debt ratios, omitted housing status.
  2. **Heavy Skew & Outliers**: Power-law distribution for annual income with ultra-high net worth outliers.
  3. **Categorical Inconsistencies**: Dirty strings with whitespace and mixed casing (e.g., `'Salaried'`, `' salaried'`, `'SALARIED'`).
  4. **High Cardinality**: Geographic city feature with primary metropolitan hubs and numerous rare secondary towns.
  5. **Rare Categories**: Obscure housing classifications.
  6. **Datetime Features**: Multi-year application timestamps (`application_date`).
  7. **Entity Identifiers**: String-based `customer_id` tracking repeated applications.
"""))

    # Code cell: Master Dataset Generation
    cells.append(('code', """# Master Dataset Generation: 32,000 Realistic Enterprise Credit Applications
def generate_master_preprocessing_dataset(n_samples=32000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    
    # 1. Identifiers: Unique customer IDs with realistic repeated applications (~3% repeats)
    n_unique_cust = int(n_samples * 0.97)
    base_ids = [f"CUST-{idx:06d}" for idx in range(100000, 100000 + n_unique_cust)]
    repeat_ids = rng.choice(base_ids, size=n_samples - n_unique_cust, replace=True).tolist()
    all_customer_ids = base_ids + repeat_ids
    rng.shuffle(all_customer_ids)
    
    # 2. Demographics & Numerical Features
    age = rng.integers(18, 72, size=n_samples)
    
    # Income: Right-skewed lognormal distribution with severe positive outliers
    raw_income = rng.lognormal(mean=10.8, sigma=0.65, size=n_samples)
    # Inject 0.5% extreme high-net-worth outliers ($1M to $4.5M)
    outlier_idx = rng.choice(n_samples, size=int(n_samples * 0.005), replace=False)
    raw_income[outlier_idx] = rng.uniform(1_000_000, 4_500_000, size=len(outlier_idx))
    income = np.round(raw_income, 2)
    
    # Credit Score: Bounded between 300 and 850 (Normal centered around 670)
    credit_score = np.clip(rng.normal(670, 75, size=n_samples).astype(int), 300, 850)
    
    # Employment Years: Correlated with age, bounded between 0 and 45
    max_possible_exp = np.maximum(0, age - 18)
    employment_years = np.clip(rng.gamma(shape=2.5, scale=2.0, size=n_samples), 0, max_possible_exp).round(1)
    
    # Financial Ratios
    debt_ratio = np.clip(rng.beta(2, 5, size=n_samples) * 1.5, 0.02, 1.4).round(4)
    credit_utilization = np.clip(rng.beta(2, 3, size=n_samples), 0.01, 1.25).round(4)
    number_of_accounts = rng.poisson(lam=5.5, size=n_samples) + 1
    
    # Average Monthly Spend: Correlated with income
    avg_monthly_spend = np.round(np.clip(
        (income / 12) * rng.uniform(0.2, 0.7, size=n_samples) + rng.normal(0, 300, size=n_samples),
        250.0, None
    ), 2)
    
    # Loan Parameters
    loan_amount = np.round(rng.choice([5000, 10000, 15000, 20000, 25000, 35000, 50000, 75000], 
                                      size=n_samples, 
                                      p=[0.15, 0.25, 0.20, 0.15, 0.10, 0.08, 0.05, 0.02]), 2)
    loan_term = rng.choice([24, 36, 60], size=n_samples, p=[0.20, 0.55, 0.25])
    
    # Interest Rate: Driven by credit score and loan term
    interest_rate = np.round(np.clip(
        24.0 - (credit_score - 300) * 0.03 + (loan_term / 12) * 0.75 + rng.normal(0, 1.2, size=n_samples),
        4.5, 32.0
    ), 2)
    
    # 3. Categorical Variables
    # City: Tier 1 hubs + numerous regional towns (high cardinality)
    top_cities = ['Karachi', 'Lahore', 'Islamabad', 'Rawalpindi', 'Faisalabad', 'Multan', 'Peshawar', 'Quetta']
    rare_cities = [f"Regional_Town_{idx:02d}" for idx in range(1, 35)]
    city_pool = top_cities + rare_cities
    city_weights = [0.28, 0.25, 0.14, 0.08, 0.06, 0.04, 0.03, 0.02] + [0.10 / len(rare_cities)] * len(rare_cities)
    city_weights = np.array(city_weights) / np.sum(city_weights)
    city = rng.choice(city_pool, size=n_samples, p=city_weights)
    
    # Education: Ordinal nature
    education_clean = rng.choice(['High School', 'Bachelor', 'Master', 'PhD'], size=n_samples, p=[0.30, 0.48, 0.18, 0.04])
    
    # Employment Type: With deliberate dirty string formatting to teach categorical normalization
    emp_type_clean = rng.choice(['Salaried', 'Self-Employed', 'Government', 'Contractor', 'Unemployed'], 
                                size=n_samples, p=[0.60, 0.22, 0.10, 0.06, 0.02])
    # Introduce inconsistent casing and whitespace in ~12% of records
    employment_type = []
    for val in emp_type_clean:
        flip = rng.random()
        if flip < 0.04:
            employment_type.append(val.lower())
        elif flip < 0.08:
            employment_type.append(f" {val} ")
        elif flip < 0.12:
            employment_type.append(val.upper())
        else:
            employment_type.append(val)
            
    marital_status = rng.choice(['Single', 'Married', 'Divorced', 'Widowed'], size=n_samples, p=[0.38, 0.48, 0.11, 0.03])
    
    # Housing Type: Including rare category 'Living with Parents' and 'Other'
    housing_type = rng.choice(['Rented', 'Mortgaged', 'Own', 'Living with Parents', 'Other'], 
                              size=n_samples, p=[0.45, 0.35, 0.15, 0.04, 0.01])
    
    application_channel = rng.choice(['Online_Web', 'Mobile_App', 'Branch_Agent', 'Direct_Mail'], 
                                     size=n_samples, p=[0.42, 0.38, 0.15, 0.05])
    
    # Binary variable: Prior default history
    has_previous_default = rng.choice([0, 1], size=n_samples, p=[0.88, 0.12])
    
    # 4. Datetime Feature: Application timestamps spanning 2022-01-01 to 2024-06-30
    start_ts = datetime(2022, 1, 1).timestamp()
    end_ts = datetime(2024, 6, 30).timestamp()
    random_ts = rng.uniform(start_ts, end_ts, size=n_samples)
    application_date = pd.to_datetime(random_ts, unit='s').strftime('%Y-%m-%d %H:%M:%S')
    
    # 5. Realistic Ground-Truth Target Generation via Logistic Probability Link
    # Higher credit score & income reduce default; high debt ratio, utilization & previous default increase it
    z_logit = (
        -1.2
        - (credit_score - 670) * 0.018
        + (debt_ratio - 0.4) * 2.8
        + (credit_utilization - 0.4) * 3.2
        + has_previous_default * 1.85
        - np.log1p(income) * 0.25
        + (interest_rate - 14.0) * 0.08
        + (employment_years < 2).astype(int) * 0.45
        + rng.normal(0, 0.4, size=n_samples)
    )
    p_default = 1.0 / (1.0 + np.exp(-z_logit))
    target_default = (rng.random(size=n_samples) < p_default).astype(int)
    
    # Assemble DataFrame
    df = pd.DataFrame({
        'customer_id': all_customer_ids,
        'age': age,
        'income': income,
        'credit_score': credit_score,
        'employment_years': employment_years,
        'city': city,
        'education': education_clean,
        'employment_type': employment_type,
        'marital_status': marital_status,
        'housing_type': housing_type,
        'number_of_accounts': number_of_accounts,
        'avg_monthly_spend': avg_monthly_spend,
        'debt_ratio': debt_ratio,
        'credit_utilization': credit_utilization,
        'has_previous_default': has_previous_default,
        'application_channel': application_channel,
        'application_date': application_date,
        'loan_amount': loan_amount,
        'loan_term': loan_term,
        'interest_rate': interest_rate,
        'target_default': target_default
    })
    
    # 6. Inject Realistic Missing Values (MCAR and MAR mechanisms)
    # Income missing in 3.5% of records (e.g. self-employed unverified)
    income_nan_idx = rng.choice(n_samples, size=int(n_samples * 0.035), replace=False)
    df.loc[income_nan_idx, 'income'] = np.nan
    
    # Employment years missing in 5.2% of records
    emp_nan_idx = rng.choice(n_samples, size=int(n_samples * 0.052), replace=False)
    df.loc[emp_nan_idx, 'employment_years'] = np.nan
    
    # Debt ratio missing in 2.8% of records
    dti_nan_idx = rng.choice(n_samples, size=int(n_samples * 0.028), replace=False)
    df.loc[dti_nan_idx, 'debt_ratio'] = np.nan
    
    # Housing type missing in 1.8% of records
    house_nan_idx = rng.choice(n_samples, size=int(n_samples * 0.018), replace=False)
    df.loc[house_nan_idx, 'housing_type'] = np.nan
    
    # Marital status missing in 1.0% of records
    mar_nan_idx = rng.choice(n_samples, size=int(n_samples * 0.010), replace=False)
    df.loc[mar_nan_idx, 'marital_status'] = np.nan

    return df

# Generate and verify dataset
df_master = generate_master_preprocessing_dataset(n_samples=32000, seed=RANDOM_STATE)
print(f"Master Dataset Generated Successfully: {df_master.shape[0]:,d} rows x {df_master.shape[1]} columns")
print(f"Target Default Distribution: {df_master['target_default'].value_counts(normalize=True).to_dict()}")
display(df_master.head(5))
"""))

    # Section 14: Data Audit Before Preprocessing
    cells.append(('markdown', """## 14. Data Audit Before Preprocessing

Before writing a single line of transformer code, a professional data scientist conducts a **structured data audit**.

Unlike Day 44's full Exploratory Data Analysis (which focuses on business discovery), a **Preprocessing Audit** has one explicit purpose:
> *Inventorying every column's mathematical nature, missingness profile, cardinality, and data hygiene flaws to select the exact transformation strategy required.*

Let us implement the custom `preprocessing_requirements()` auditor function:
"""))

    # Code cell: Preprocessing Requirements Function
    cells.append(('code', """# Professional Preprocessing Requirements Auditor Function
def preprocessing_requirements(df, target_col='target_default'):
    \"\"\"
    Analyzes an analytical dataset and generates an actionable preprocessing audit
    categorizing features by data type, missingness, cardinality, and hygiene issues.
    \"\"\"
    total_rows = len(df)
    audit_records = []
    
    for col in df.columns:
        n_missing = df[col].isna().sum()
        pct_missing = (n_missing / total_rows) * 100
        n_unique = df[col].nunique(dropna=False)
        dtype = str(df[col].dtype)
        
        # Categorize feature role
        if col == target_col:
            category = 'TARGET'
            recommended_action = 'Separate into y; check for imbalance & direct leakage'
        elif 'id' in col.lower() or col.endswith('_id'):
            category = 'IDENTIFIER'
            recommended_action = 'Drop from X; retain for audit logging or group-split'
        elif 'date' in col.lower() or 'time' in col.lower() or dtype.startswith('datetime'):
            category = 'DATETIME'
            recommended_action = 'Parse to datetime; extract cyclical/calendar components'
        elif df[col].dropna().isin([0, 1]).all() and n_unique <= 3:
            category = 'BINARY'
            recommended_action = 'Pass through as 0/1 indicator or impute mode if missing'
        elif pd.api.types.is_numeric_dtype(df[col]):
            # Check for discrete vs continuous
            if n_unique < 15:
                category = 'NUMERICAL (DISCRETE)'
                recommended_action = 'SimpleImputer(median) -> StandardScaler / Pass-through'
            else:
                skew = df[col].dropna().skew()
                if abs(skew) > 1.5:
                    category = f'NUMERICAL (SKEWED, skew={skew:.1f})'
                    recommended_action = 'SimpleImputer(median) -> PowerTransformer/Log1p -> RobustScaler'
                else:
                    category = 'NUMERICAL (CONTINUOUS)'
                    recommended_action = 'SimpleImputer(median) -> StandardScaler'
        else:
            # String / Object / Categorical
            if n_unique > 30:
                category = f'CATEGORICAL (HIGH-CARD, {n_unique} levels)'
                recommended_action = 'Group rare categories into "Other" -> OneHotEncoder'
            else:
                category = f'CATEGORICAL (NOMINAL, {n_unique} levels)'
                recommended_action = 'Clean whitespace/case -> SimpleImputer(most_frequent) -> OneHotEncoder'
                
        audit_records.append({
            'Column': col,
            'Dtype': dtype,
            'Missing_Count': n_missing,
            'Missing_Pct': f"{pct_missing:.2f}%",
            'Unique_Values': n_unique,
            'Detected_Category': category,
            'Recommended_Action': recommended_action
        })
        
    audit_df = pd.DataFrame(audit_records)
    return audit_df

audit_report = preprocessing_requirements(df_master, target_col='target_default')
print("--- PREPROCESSING AUDIT REPORT ---")
display(audit_report)
"""))

    # Section 15: Target and Feature Separation
    cells.append(('markdown', """## 15. Target and Feature Separation ($X$ and $y$)

The very first code operation after loading raw analytical data must be separating the feature matrix $X$ from the target vector $y$.

```python
X = df.drop(columns=['target_default'])
y = df['target_default']
```

### Why Target Separation MUST Precede Preprocessing:
1. **Preventing Catastrophic Target Leakage**: If the target column remains in the DataFrame while you apply transformers (e.g., imputer, scaler, or encoder), the target will either be scaled or inadvertently used to impute missing predictor values.
2. **Strict Epistemic Isolation**: The target $y$ represents the true state of nature you are attempting to forecast. Feature transformers must operate in pure ignorance of $y$.
"""))

    # Code cell: Target separation
    cells.append(('code', """# Separating Predictors (X) from Target (y)
X_raw = df_master.drop(columns=['target_default'])
y_raw = df_master['target_default']

print(f"X shape : {X_raw.shape} (Predictor features)")
print(f"y shape : {y_raw.shape} (Target vector)")
print(f"Target Default Rate: {y_raw.mean():.4f} ({y_raw.sum():,d} defaults)")
"""))

    # Section 16: Feature Type Taxonomy
    cells.append(('markdown', """## 16. Feature Type Taxonomy & Transformation Mapping

Every column in your feature matrix demands a specific mathematical treatment based on its mathematical type:

```text
                           FEATURE TAXONOMY IN df_master
                                         │
    ┌────────────────┬───────────────────┼───────────────────┬────────────────┐
    ▼                ▼                   ▼                   ▼                ▼
[NUMERICAL]      [NOMINAL]           [ORDINAL]           [BINARY]         [DATETIME]
Continuous &     Unordered strings   Rank-ordered        Boolean flags    ISO Timestamps
Discrete ratios  (City, Channel,     (Education Level)   (Previous        (Application
(Age, Income,    Marital Status,                         Default)         Date)
Credit Score)    Employment Type)
    │                │                   │                   │                │
[TREATMENT]      [TREATMENT]         [TREATMENT]         [TREATMENT]      [TREATMENT]
Median Impute    Clean Casing        OrdinalEncoder      Mode Impute      Extract Year,
Skew Transform   Most-Frequent /     Explicit Order:     Pass-through     Month, Day,
Robust/Standard  OneHotEncoder       [HS, BS, MS, PhD]   as 0/1           DayOfWeek
Scaler           handle_unknown='ignore'
```

Let us programmatically partition feature names into specific lists:
"""))

    # Code cell: Feature Type Lists
    cells.append(('code', """# Explicit Feature Type Classification
IDENTIFIER_COLS = ['customer_id']

NUMERICAL_COLS = [
    'age', 'income', 'credit_score', 'employment_years',
    'number_of_accounts', 'avg_monthly_spend', 'debt_ratio',
    'credit_utilization', 'loan_amount', 'loan_term', 'interest_rate'
]

NOMINAL_CATEGORICAL_COLS = [
    'city', 'employment_type', 'marital_status', 
    'housing_type', 'application_channel'
]

ORDINAL_CATEGORICAL_COLS = ['education']

BINARY_COLS = ['has_previous_default']

DATETIME_COLS = ['application_date']

print("FEATURE TAXONOMY VERIFICATION:")
print(f"  * Identifier Columns          ({len(IDENTIFIER_COLS)}) : {IDENTIFIER_COLS}")
print(f"  * Numerical Features          ({len(NUMERICAL_COLS)}) : {NUMERICAL_COLS}")
print(f"  * Nominal Categorical Features({len(NOMINAL_CATEGORICAL_COLS)}) : {NOMINAL_CATEGORICAL_COLS}")
print(f"  * Ordinal Categorical Features({len(ORDINAL_CATEGORICAL_COLS)}) : {ORDINAL_CATEGORICAL_COLS}")
print(f"  * Binary Features             ({len(BINARY_COLS)}) : {BINARY_COLS}")
print(f"  * Datetime Features           ({len(DATETIME_COLS)}) : {DATETIME_COLS}")
print(f"Total Features Accounted For  : {len(IDENTIFIER_COLS) + len(NUMERICAL_COLS) + len(NOMINAL_CATEGORICAL_COLS) + len(ORDINAL_CATEGORICAL_COLS) + len(BINARY_COLS) + len(DATETIME_COLS)} (Expected: {X_raw.shape[1]})")
"""))

    # Section 17: Identifiers
    cells.append(('markdown', """## 17. Entity Identifiers: Why IDs Must NEVER Be Scaled or Modeled

Consider `customer_id` (`CUST-104921`).
Beginner practitioners frequently make the fatal mistake of label-encoding or hashing customer IDs and feeding them into models as numeric features.

### Why Treating IDs as Features Causes Catastrophic Failure:
1. **Spurious Correlation & Memorization**: A decision tree or neural network will learn rules like:
   $$\\text{If } customer\\_id > 108420 \\implies \\text{Default = 1}$$
   This is pure arbitrary noise. The ID has no causal or predictive connection to the applicant's creditworthiness.
2. **Inability to Generalize to Future Applicants**: When a new customer applies in production with ID `CUST-999999`, the model has never encountered this value. It either predicts garbage or raises an error.

### What Should You Do With Identifier Columns?
* **Drop from Training Matrix $X$**: Retain them only in an external lookup table or dataframe index for end-to-end auditability and logging.
* **Use for Entity-Aware Partitioning**: If a customer applied 3 times in historical records, their `customer_id` must be used with `GroupShuffleSplit` or `GroupKFold` so that all 3 applications stay within the same partition.
"""))

    # Section 18: High-Cardinality Categorical Features
    cells.append(('markdown', """## 18. High-Cardinality Categorical Features

> **Definition:**
> A **high-cardinality feature** is a categorical variable with an exceptionally large number of distinct unique levels relative to the sample size (e.g., ZIP codes, geographic towns, manufacturer part numbers).

In `df_master`, our `city` column contains 8 major metropolitan centers and 34 regional towns (42 unique values).

### Why Naive One-Hot Encoding Fails on High-Cardinality Features:
1. **Curse of Dimensionality**: One-hot encoding 1,000 ZIP codes generates 1,000 sparse columns, vastly expanding matrix width, diluting statistical degrees of freedom, and slowing gradient computation.
2. **Severe Overfitting on Rare Levels**: A town with only 2 records in the training set might have 1 default ($50\\%$ rate) purely by chance. The model assigns an enormous unregularized coefficient to `city_Regional_Town_17`.

### Enterprise Solution for Day 46: Rare Category Grouping
Group all categories appearing below a minimum frequency threshold (e.g., less than $2\\%$ of records) into a single unified composite category: `'Other'`.
"""))

    # Code cell: High cardinality grouping demo
    cells.append(('code', """# High-Cardinality Mitigation: Grouping Rare Levels into 'Other'
print(f"Unique cities before grouping: {X_raw['city'].nunique()}")
print("\\nTop 10 Most Frequent Cities:")
print(X_raw['city'].value_counts().head(10))

def group_rare_categories(series, threshold_pct=0.02):
    \"\"\"Groups all category values occurring in less than threshold_pct of rows into 'Other'.\"\"\"
    counts = series.value_counts(normalize=True)
    frequent_categories = counts[counts >= threshold_pct].index
    return series.apply(lambda val: val if val in frequent_categories else 'Other')

# Demonstrate grouping on city
city_grouped = group_rare_categories(X_raw['city'], threshold_pct=0.02)
print(f"\\nUnique cities AFTER grouping rare levels (< 2%): {city_grouped.nunique()}")
print(city_grouped.value_counts())
"""))

    return cells
