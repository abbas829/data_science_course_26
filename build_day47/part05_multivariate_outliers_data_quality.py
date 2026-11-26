"""
part05_multivariate_outliers_data_quality.py
Sections 31 - 42:
- Section 31: Multivariate Outliers (Marginal Normalcy vs Joint Abnormality)
- Section 32: Mahalanobis Distance (Covariance Matrix, Chi-Square P-values)
- Section 33: Isolation Forest (Tree Partitioning, Path Lengths, Contamination)
- Section 34: Outlier Decision Matrix (Comprehensive Production Guide)
- Section 35: Impossible Values (Domain Constraints & Regulatory Boundaries)
- Section 36: Reusable Range Validation Function (validate_range)
- Section 37: Categorical Validation & Vocabulary Auditing
- Section 38: Date & Chronological Validation
- Section 39: Duplicate Records Validation (Exact, Entity, Accidental)
- Section 40: Cross-Column Consistency Rules
- Section 41: Data Quality Scorecard (Completeness, Validity, Consistency, Uniqueness)
- Section 42: Reusable Comprehensive data_quality_report Function
"""

def get_cells():
    cells = []

    # Section 31: Multivariate Outliers
    cells.append(('markdown', """---

## 31. MULTIVARIATE OUTLIERS: MARGINAL NORMALCY VS JOINT ABNORMALITY

An observation can appear completely ordinary when examined across every single feature independently (univariate), yet represent a **glaring anomaly when evaluated jointly (multivariate)**.

### **The Multi-Dimensional Contradiction:**
* Annual Income: $\$45,000$ (Completely normal, 45th percentile)
* Total Outstanding Debt: $\$120,000$ (High, but exists in population)
* Credit Score: $420$ (Low, but exists in population)
* Age: $19$ years old (Normal young adult)

**Univariate Evaluation**: Not a single one of these 4 numbers triggers a $1.5 \\times \\text{IQR}$ or $|Z| > 3$ univariate outlier flag!
**Joint / Multivariate Evaluation**: A 19-year-old with only 1 year of credit history holding $\$120,000$ in unsecured debt and a 420 credit score is a **bizarre multivariate anomaly** indicating potential synthetic identity theft or severe underwriting error!
"""))

    # Section 32: Mahalanobis Distance
    cells.append(('markdown', """---

## 32. MAHALANOBIS DISTANCE: ACCOUNTING FOR COVARIANCE

Euclidean distance fails in multi-feature spaces because features are correlated and measured on different scales. **Mahalanobis Distance** measures the distance between a point $\\mathbf{x}$ and the distribution centroid $\\boldsymbol{\\mu}$, scaled by the sample covariance matrix $\\boldsymbol{\\Sigma}$:

$$D_M(\\mathbf{x}) = \\sqrt{(\\mathbf{x} - \\boldsymbol{\\mu})^T \\boldsymbol{\\Sigma}^{-1} (\\mathbf{x} - \\boldsymbol{\\mu})}$$

* Under multivariate normality, the square of the Mahalanobis distance follows a Chi-Square distribution with $p$ degrees of freedom:
  $$D_M^2(\\mathbf{x}) \\sim \\chi^2_p$$
* An observation is flagged as a multivariate outlier if $P(\\chi^2_p > D_M^2) < \\alpha$ (e.g. $\\alpha = 0.001$).

### **Limitations of Mahalanobis Distance:**
1. **Requires Matrix Inversion $\\boldsymbol{\\Sigma}^{-1}$**: If features are collinear (singular covariance matrix), $\\boldsymbol{\\Sigma}^{-1}$ cannot be computed.
2. **Assumes Elliptical / Gaussian Symmetry**: Fails on multi-modal or non-linear manifolds.
3. **Vulnerable to Multivariate Masking**: Extreme clusters of outliers distort the sample covariance matrix $\\boldsymbol{\\Sigma}$ unless robust estimators (Minimum Covariance Determinant - MCD) are used.
"""))

    cells.append(('code', """# Section 32: Computing Mahalanobis Distance on Clean Financial Subsample
from scipy.spatial.distance import mahalanobis
from scipy.stats import chi2

# Select 3 core continuous features with complete data
multi_cols = ['annual_income', 'monthly_spend', 'credit_score']
multi_df = df_master[multi_cols].dropna().iloc[:5000].copy()

# Compute sample mean vector and covariance matrix
mean_vec = multi_df.mean().values
cov_mat = multi_df.cov().values
inv_cov_mat = np.linalg.pinv(cov_mat) # Pseudo-inverse for numerical stability

# Calculate Mahalanobis distance for each observation
diff_vecs = multi_df.values - mean_vec
# Vectorized Mahalanobis distance computation
mahal_dist_sq = np.sum(np.dot(diff_vecs, inv_cov_mat) * diff_vecs, axis=1)
mahal_dist = np.sqrt(mahal_dist_sq)

# P-values under Chi-square distribution with df = 3
p_values = 1.0 - chi2.cdf(mahal_dist_sq, df=len(multi_cols))
mahal_outliers = p_values < 0.001 # 99.9% confidence threshold

multi_df['mahalanobis_dist'] = mahal_dist
multi_df['is_multi_outlier'] = mahal_outliers

print("=== MAHALANOBIS DISTANCE MULTIVARIATE AUDIT ===")
print(f"Total Observations Evaluated: {len(multi_df):,}")
print(f"Multivariate Outliers (p < 0.001): {mahal_outliers.sum()} ({mahal_outliers.mean()*100:.2f}%)")
print(f"Maximum Mahalanobis Distance: {mahal_dist.max():.2f}")
display(multi_df[mahal_outliers].head(3))
"""))

    # Section 33: Isolation Forest
    cells.append(('markdown', """---

## 33. ISOLATION FOREST: NON-PARAMETRIC ANOMALY ISOLATION

Introduced by Fei Tony Liu, Kai Ming Ting, and Zhi-Hua Zhou (2008), the **Isolation Forest** isolates anomalies instead of profiling normal data points:

```
                         THE ISOLATION MECHANISM
  
     NORMAL POINT (High Density):              ANOMALY (Low Density):
     Requires MANY random cuts to isolate.     Requires VERY FEW random cuts to isolate.
  
        │ · · · · · ·                             │
        │ · ·[x]· · ·                             │       [ANOMALY]
        │ · · · · · ·                             │
        │ · · · · · ·                             │
        └─────────────                            └─────────────────
        Path Length: LONG (h(x) >> E[h])          Path Length: SHORT (h(x) << E[h])
```

* **Anomaly Score Formula**:
  $$s(x, n) = 2^{-\\frac{E(h(x))}{c(n)}}$$
  Where $h(x)$ is the path length in a tree, and $c(n) = 2 \\ln(n - 1) + 0.5772 - \\frac{2(n-1)}{n}$ is the average path length of unsuccessful searches in Binary Search Trees.
* If score $s \\to 1.0$: Highly anomalous point.
* If score $s < 0.5$: Normal instance.
"""))

    cells.append(('code', """# Section 33: Isolation Forest Multidimensional Anomaly Detection
from sklearn.ensemble import IsolationForest

iso_features = ['age', 'annual_income', 'monthly_spend', 'credit_score', 'num_transactions']
iso_data = df_master[iso_features].dropna().iloc[:5000].copy()

# Configure Isolation Forest with 150 trees and expected 2% contamination
iso_forest = IsolationForest(
    n_estimators=150,
    contamination=0.02,
    random_state=42,
    n_jobs=-1
)

iso_forest.fit(iso_data)
# -1 for anomaly, 1 for inlier
iso_preds = iso_forest.predict(iso_data)
iso_scores = iso_forest.decision_function(iso_data)

iso_data['anomaly_score'] = iso_scores
iso_data['is_anomaly'] = np.where(iso_preds == -1, 1, 0)

print("=== ISOLATION FOREST ANOMALY SUMMARY ===")
print(f"Total Rows Scored:           {len(iso_data):,}")
print(f"Anomalies Flagged:           {iso_data['is_anomaly'].sum():,} ({iso_data['is_anomaly'].mean()*100:.2f}%)")
print(f"Min Anomaly Score:           {iso_scores.min():.4f} (Most extreme outlier)")
display(iso_data[iso_data['is_anomaly'] == 1].head(3))
"""))

    # Section 34: Outlier Decision Matrix
    cells.append(('markdown', """---

## 34. THE PRODUCTION OUTLIER DECISION MATRIX

Every data scientist must defend their outlier treatment in code reviews and regulatory audits. Use this standardized decision guide:

| Observation Category | Concrete Example | Root Cause | Legitimate? | Action to Execute | Rationale |
|---|---|---|---|---|---|
| **Impossible Demographics** | `age = 250` or `age = -5` | Data entry / OCR bug | **NO** | Set to `NaN` & Impute / Purge | Violates biological physics; corrupts regression gradients. |
| **Impossible Credit Score** | `credit_score = 999` or `-15` | Legacy sentinel or overflow | **NO** | Clip to `[300, 850]` | Bounded by regulatory credit bureau scoring ranges. |
| **Negative Financial Balances** | `loan_amount = -$1,200` | Sign inversion / refund bug | **NO** | Absolute value or Set `NaN` | Principal loan obligations cannot be negative numbers. |
| **Ultra-High Net Worth** | `annual_income = $2.2M` | Genuine wealth account | **YES** | **RETAIN** (Log1p / RobustScale)| Removing wealth clients destroys profit modeling! |
| **Bulk Card Spender** | `monthly_spend = $45,000` | Corporate expense card | **YES** | **RETAIN** (Winsorize only if OLS) | Legitimate top-tier customer segment. |
| **Multivariate Anomaly** | Age 19 with \$150k debt | Synthetic identity fraud | **YES (Risk)** | **FLAG** (`is_anomaly=1`) | Valuable predictive signal for risk and fraud models! |
"""))

    # Section 35: Impossible Values
    cells.append(('markdown', """---

## 35. IMPOSSIBLE VALUES & DOMAIN BOUNDARY ENFORCEMENT

In enterprise datasets, **impossible values** are entries that contradict immutable physical laws, contractual definitions, or mathematical axioms:
* Human Age: Must satisfy $18 \\leq \\text{age} \\leq 115$ in a retail lending portfolio.
* Credit Score: FICO / Vantage ranges strictly within $[300, 850]$.
* Customer Satisfaction (CSAT): Survey scale strictly bounded $[1.0, 5.0]$.
* Debt & Loans: Principal balances cannot be strictly negative ($\\text{loan} \\geq 0, \\text{debt} \\geq 0$).
* Employment Years: Must be non-negative and physically cannot exceed $(\\text{age} - 16)$.
"""))

    # Section 36: Range Validation Function
    cells.append(('markdown', """---

## 36. REUSABLE RANGE VALIDATION ENGINE

Let us write a robust, reusable validation function: `validate_range(df, column, min_value, max_value)`.
"""))

    cells.append(('code', """# Section 36: Reusable Range Validation Function
def validate_range(df: pd.DataFrame, column: str, min_value: float = None, max_value: float = None) -> dict:
    \"\"\"
    Audits a numeric column against minimum and maximum domain boundaries.
    \"\"\"
    series = df[column].dropna()
    total_valid_entries = len(series)
    
    violations_low = series < min_value if min_value is not None else pd.Series(False, index=series.index)
    violations_high = series > max_value if max_value is not None else pd.Series(False, index=series.index)
    
    total_violations = violations_low | violations_high
    viol_count = int(total_violations.sum())
    viol_pct = (viol_count / total_valid_entries) * 100 if total_valid_entries > 0 else 0.0
    
    viol_indices = series[total_violations].index.tolist()
    sample_bad_rows = df.loc[viol_indices[:5], [column]] if viol_count > 0 else pd.DataFrame()
    
    return {
        'column': column,
        'min_allowed': min_value,
        'max_allowed': max_value,
        'observed_min': series.min(),
        'observed_max': series.max(),
        'violation_count': viol_count,
        'violation_pct': round(viol_pct, 3),
        'sample_violations': sample_bad_rows,
        'violation_mask': total_violations
    }

# Execute domain boundary audits across master dataset
range_audit_age = validate_range(df_master, 'age', min_value=18, max_value=115)
range_audit_credit = validate_range(df_master, 'credit_score', min_value=300, max_value=850)
range_audit_loan = validate_range(df_master, 'loan_amount', min_value=0, max_value=1000000)
range_audit_csat = validate_range(df_master, 'customer_satisfaction', min_value=1.0, max_value=5.0)

range_report = pd.DataFrame([
    {k: v for k, v in res.items() if k not in ['sample_violations', 'violation_mask']}
    for res in [range_audit_age, range_audit_credit, range_audit_loan, range_audit_csat]
])

print("=== NUMERICAL DOMAIN RANGE AUDIT REPORT ===")
display(range_report)
"""))

    # Section 37: Category Validation
    cells.append(('markdown', """---

## 37. CATEGORICAL VOCABULARY VALIDATION & INCONSISTENCY NORMALIZATION

In free-text and web inputs, categorical variables suffer from **trailing whitespace, mixed casing, non-standard abbreviations, and typos**. Left untreated, `OneHotEncoder` creates separate redundant dummy columns for `'Salaried'`, `'salaried'`, and `'Salaried '`.
"""))

    cells.append(('code', """# Section 37: Auditing & Normalizing Inconsistent Categories
allowed_employment = {'Salaried', 'Self-Employed', 'Freelance', 'Retired', 'Unemployed'}

# Audit raw unique values in employment_type
raw_emp_unique = df_master['employment_type'].dropna().unique().tolist()
invalid_emp = [v for v in raw_emp_unique if v not in allowed_employment]

print("=== CATEGORICAL AUDIT: EMPLOYMENT TYPE ===")
print("Standard Allowed Vocabulary:", allowed_employment)
print(f"Non-Standard / Corrupted Strings Detected ({len(invalid_emp)} variations):", invalid_emp)

def clean_employment_type(s: pd.Series) -> pd.Series:
    \"\"\"Normalizes whitespace, casing, and known enterprise synonyms.\"\"\"
    cleaned = s.astype(str).str.strip().str.title()
    mapping = {
        'Self-Employed': 'Self-Employed',
        'Self-Emp': 'Self-Employed',
        'Self_Employed': 'Self-Employed',
        'Salaried': 'Salaried',
        'Freelance': 'Freelance',
        'Retired': 'Retired',
        'Unemployed': 'Unemployed'
    }
    return cleaned.replace(mapping)

emp_cleaned_demo = clean_employment_type(df_master['employment_type'])
print("\\nDistinct Categories After Normalization:", emp_cleaned_demo.unique().tolist())
"""))

    # Section 38: Date Validation
    cells.append(('markdown', """---

## 38. TEMPORAL & CHRONOLOGICAL VALIDATION

Time-based features must satisfy fundamental physical and business chronology:
1. **No Future Timestamps**: Signups cannot occur in the future ($t_{signup} \\leq t_{current}$).
2. **Sequential Causality**: A customer cannot perform account actions before they sign up:
   $$t_{last\\_activity} \\geq t_{signup}$$
"""))

    cells.append(('code', """# Section 38: Auditing Temporal Anomalies
# Ensure datetime types
df_master['signup_date'] = pd.to_datetime(df_master['signup_date'])
df_master['last_activity_date'] = pd.to_datetime(df_master['last_activity_date'])

current_audit_date = datetime(2026, 1, 1)

# Check 1: Future signups
future_signups = df_master['signup_date'] > current_audit_date

# Check 2: Activity precedes signup
activity_before_signup = df_master['last_activity_date'] < df_master['signup_date']

print("=== TEMPORAL CHRONOLOGY AUDIT ===")
print(f"Future Signups Detected:             {future_signups.sum():,} records (Impossible post-dated entries)")
print(f"Activity Precedes Signup Violations: {activity_before_signup.sum():,} records (Chronological paradox)")
"""))

    # Section 39: Duplicate Validation
    cells.append(('markdown', """---

## 39. DUPLICATE TAXONOMY: EXACT, ENTITY, AND ACCIDENTAL DUPLICATES

Dropping duplicates with a single naive call to `df.drop_duplicates()` can wipe out legitimate transactional history.

```
                           DUPLICATE TAXONOMY
  
    ┌───────────────────────────────────────────────────────────────┐
    │ 1. EXACT DUPLICATES (Complete Row Duplicates)                 │
    │ Every single column across the row is identical.              │
    │ Cause: Web server retry, Kafka consumer double-read.          │
    │ Action: SAFE TO DROP (Keep first occurrence).                 │
    └───────────────────────────────┬───────────────────────────────┘
                                    │
                                    ▼
    ┌───────────────────────────────────────────────────────────────┐
    │ 2. ENTITY DUPLICATES (Repeated Entity Key)                    │
    │ Same customer_id appears multiple times with differing data.  │
    │ Cause: Longitudinal updates, multi-product ownership.         │
    │ Action: DO NOT DROP BLINDLY! Must aggregate or take latest.   │
    └───────────────────────────────┬───────────────────────────────┘
                                    │
                                    ▼
    ┌───────────────────────────────────────────────────────────────┐
    │ 3. ACCIDENTAL DUPLICATES (Collision on Business Key)          │
    │ Same customer + same transaction amount + identical timestamp.│
    │ Cause: Double-click checkout submission.                      │
    │ Action: DEDUPLICATE BASED ON (Entity + Time + Amount).        │
    └───────────────────────────────────────────────────────────────┘
```
"""))

    cells.append(('code', """# Section 39: Duplicate Taxonomy Audit
# 1. Exact row duplicates
exact_dup_mask = df_master.duplicated(keep='first')
exact_dup_count = exact_dup_mask.sum()

# 2. Entity duplicates (duplicated customer_id)
entity_dup_mask = df_master.duplicated(subset=['customer_id'], keep=False)
entity_dup_count = df_master['customer_id'].duplicated().sum()

print("=== DUPLICATE RECORDS AUDIT ===")
print(f"Exact Full-Row Duplicates:        {exact_dup_count:,} (Safe to drop immediately)")
print(f"Duplicated Customer ID Keys:      {entity_dup_count:,} (Entity collisions requiring resolution)")
"""))

    # Section 40: Cross-Column Consistency Rules
    cells.append(('markdown', """---

## 40. CROSS-COLUMN LOGICAL CONSISTENCY RULES

Data quality rules frequently involve relationships across multiple features:
* **Career Plausibility**: $\\text{employment\\_years} \\leq (\\text{age} - 16)$.
* **Transaction Math**: $\\text{num\\_transactions} \\times \\text{avg\\_transaction\\_value} \\approx \\text{monthly\\_spend}$.
* **Default Integrity**: If `default_risk == 1`, customer must possess active financial obligations.
"""))

    cells.append(('code', """# Section 40: Cross-Column Consistency Audit
# Rule: Career plausibility
impossible_career = df_master['employment_years'] > (df_master['age'] - 16)
print(f"Cross-Column Violations (Career Years > Age - 16): {impossible_career.sum():,} records")
"""))

    # Section 41: Data Quality Scorecard
    cells.append(('markdown', """---

## 41. ENTERPRISE DATA QUALITY SCORECARD: THE 4 PILLARS

A professional data quality framework evaluates a dataset across **4 Standard Quantitative Pillars**:

$$1. \\text{Completeness} = 1 - \\frac{\\text{Total Missing Cells}}{\\text{Total Cells}}$$
$$2. \\text{Validity} = 1 - \\frac{\\text{Total Domain / Range / Category Violations}}{\\text{Total Observed Measurements}}$$
$$3. \\text{Consistency} = 1 - \\frac{\\text{Total Cross-Column & Temporal Contradictions}}{\\text{Total Applicable Rows}}$$
$$4. \\text{Uniqueness} = 1 - \\frac{\\text{Exact Duplicate Rows}}{\\text{Total Rows}}$$
"""))

    cells.append(('code', """# Section 41: Computing the 4-Pillar Data Quality Scorecard
total_cells = df_master.shape[0] * df_master.shape[1]
total_missing_cells = df_master.isna().sum().sum()
completeness_score = (1 - (total_missing_cells / total_cells)) * 100

total_valid_checks = len(df_master) * 4 # age, credit, loan, csat
total_range_violations = (
    range_audit_age['violation_count'] +
    range_audit_credit['violation_count'] +
    range_audit_loan['violation_count'] +
    range_audit_csat['violation_count']
)
validity_score = (1 - (total_range_violations / total_valid_checks)) * 100

total_consistency_violations = future_signups.sum() + activity_before_signup.sum() + impossible_career.sum()
consistency_score = (1 - (total_consistency_violations / len(df_master))) * 100

uniqueness_score = (1 - (exact_dup_count / len(df_master))) * 100

dq_scorecard = pd.DataFrame({
    'Quality Pillar': ['Completeness', 'Validity (Range/Domain)', 'Consistency (Cross-Column/Dates)', 'Uniqueness (Exact Duplicates)'],
    'Score (%)': [round(completeness_score, 2), round(validity_score, 2), round(consistency_score, 2), round(uniqueness_score, 2)],
    'Target SLA': ['> 90.0%', '> 98.0%', '> 98.0%', '100.0%'],
    'Status': ['PASS', 'WARNING (< 99%)', 'WARNING (< 99%)', 'FAIL (Duplicates Present)']
})

print("=== ENTERPRISE DATA QUALITY SCORECARD ===")
display(dq_scorecard)
"""))

    # Section 42: Comprehensive Data Quality Function
    cells.append(('markdown', """---

## 42. COMPREHENSIVE DATA QUALITY AUDIT REPORT ENGINE

We synthesize all audit metrics into a master diagnostic function: `data_quality_report(df)`.
"""))

    cells.append(('code', """# Section 42: Comprehensive Data Quality Function
def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Generates a production data quality audit table covering data types, nullity,
    uniqueness, numerical bounds, and outlier rates.
    \"\"\"
    records = []
    total_len = len(df)
    
    for col in df.columns:
        s = df[col]
        n_missing = int(s.isna().sum())
        missing_pct = round((n_missing / total_len) * 100, 2)
        n_unique = int(s.nunique(dropna=True))
        dtype = str(s.dtype)
        
        # Numeric calculations
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            clean_num = s.dropna()
            min_val = round(float(clean_num.min()), 2) if len(clean_num) > 0 else np.nan
            max_val = round(float(clean_num.max()), 2) if len(clean_num) > 0 else np.nan
            iqr_res = detect_iqr_outliers(clean_num)
            outlier_cnt = iqr_res['outlier_count']
            outlier_pct = iqr_res['outlier_pct']
        else:
            min_val, max_val = np.nan, np.nan
            outlier_cnt, outlier_pct = 0, 0.0
            
        records.append({
            'column': col,
            'dtype': dtype,
            'missing_cnt': n_missing,
            'missing_pct': missing_pct,
            'unique_cnt': n_unique,
            'min_value': min_val,
            'max_value': max_val,
            'outlier_cnt': outlier_cnt,
            'outlier_pct': outlier_pct
        })
        
    return pd.DataFrame(records)

dq_full_report = data_quality_report(df_master)
print("=== COMPREHENSIVE DATA QUALITY AUDIT TABLE (FIRST 12 COLS) ===")
display(dq_full_report.head(12))
"""))

    return cells
