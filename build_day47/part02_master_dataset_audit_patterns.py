"""
part02_master_dataset_audit_patterns.py
Sections 4 - 9:
- Section 4: Master Dataset Generation (50,000+ rows, 22 columns, MCAR, MAR, MNAR, errors, duplicates, outliers)
- Section 5: Missing Data Audit (Reusable missing_data_report function)
- Section 6: Missingness Visualizations (Bar chart, Nullity Matrix, Heatmap, Group breakdowns)
- Section 7: Missingness Patterns & Nullity Correlation (Co-occurrence, Phi coefficient, Correlation != Causality)
- Section 8: Missingness Indicators as Features (Leakage, Operational artifacts, Value)
- Section 9: Missingness vs Target Analysis (Default rate by missingness, Statistical testing)
"""

def get_cells():
    cells = []

    # Section 4
    cells.append(('markdown', """---

## 4. MASTER ENTERPRISE DATASET: 50,000 CUSTOMER RECORDS

To master real-world data quality, missingness diagnostics, and outlier treatment, we must work with data that mirrors real enterprise complexities: **skewed distributions, multi-level missingness mechanisms (MCAR, MAR, MNAR), legitimate high-value extremes, impossible measurement blunders, inconsistent categories, and temporal anomalies.**

We generate a realistic financial customer dataset containing **50,000 customer records** across 22 business features:
1. `customer_id`: Unique identifier (e.g. `CUST-00001`)
2. `age`: Customer age (years)
3. `gender`: Reported gender
4. `education`: Educational attainment
5. `employment_type`: Primary employment classification
6. `annual_income`: Total gross annual income (\$) (Right-skewed)
7. `monthly_spend`: Average monthly card spend (\$)
8. `credit_score`: Bureau credit rating (FICO scale: 300 to 850)
9. `debt`: Current outstanding consumer debt (\$)
10. `loan_amount`: Current principal loan balance (\$)
11. `employment_years`: Years in current career/job
12. `city`: Metropolitan residence
13. `customer_segment`: Tier classification (`Bronze`, `Silver`, `Gold`, `Platinum`)
14. `account_age_months`: Customer relationship duration (months)
15. `num_transactions`: Monthly transaction volume
16. `avg_transaction_value`: Mean currency spent per transaction (\$)
17. `customer_satisfaction`: CSAT survey rating (1.0 to 5.0)
18. `support_calls`: Count of customer support interactions
19. `late_payments`: Count of 30+ day delinquent cycles
20. `default_risk`: Binary target indicator (1 = Default/High Risk, 0 = In Good Standing)
21. `signup_date`: Initial onboarding timestamp
22. `last_activity_date`: Most recent customer engagement timestamp

### **Deliberate Injectors of Real-World Entropy:**
* **MCAR Mechanism**: `customer_satisfaction` survey dropouts (12% purely random) and `city` (4% purely random dropouts due to geo-lookup service timeouts).
* **MAR Mechanism**: `annual_income` missingness conditioned on `employment_type` (e.g., Freelance / Unemployed / Retired borrowers have a 35% non-reporting rate, while Salaried corporate employees have only 4%).
* **MNAR Simulation**: `debt` missingness conditioned on the **underlying debt amount itself** (borrowers with true debt > \$65,000 have a 50% non-disclosure probability due to financial distress stigma).
* **Legitimate High-Value Extremes**: Ultra-high-net-worth clients (\$800k - \$2.2M income, \$35k monthly spend).
* **Impossible Domain Violations**: `age = 250`, `age = -5`, `credit_score = 999`, `loan_amount = -500`.
* **Inconsistent Categorical Encodings**: Mixed casing, whitespace, and abbreviations (`'Salaried '`, `'salaried'`, `'Self-Emp'`, `'SELF_EMPLOYED'`).
* **Duplicate Records**: Exact row duplications and repeated customer entity keys.
* **Temporal Anomalies**: Post-dated signups in 2028 and `last_activity_date` occurring chronologically before `signup_date`.
"""))

    cells.append(('code', """# Master Dataset Generation (50,000 Rows)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta

np.random.seed(42)
N = 50000

# 1. Base Demographics & Identifiers
customer_ids = [f"CUST-{i:05d}" for i in range(1, N + 1)]

# Age: Log-normal skewed centered around 40
age_raw = np.random.normal(loc=41, scale=13, size=N).clip(18, 85).round().astype(int)

gender = np.random.choice(['Female', 'Male', 'Non-Binary'], size=N, p=[0.49, 0.49, 0.02])

education_base = np.random.choice(
    ['High School', 'Bachelor', 'Master', 'Doctorate', 'Other'],
    size=N,
    p=[0.25, 0.45, 0.20, 0.05, 0.05]
)

# Employment distribution
employment_base = np.random.choice(
    ['Salaried', 'Self-Employed', 'Freelance', 'Retired', 'Unemployed'],
    size=N,
    p=[0.55, 0.20, 0.10, 0.10, 0.05]
)

# Employment Years logically bounded by age
max_possible_years = np.maximum(0, age_raw - 18)
employment_years = np.minimum(
    max_possible_years,
    np.random.exponential(scale=7, size=N).round().astype(int)
)
# For retired/unemployed, adjust employment years
employment_years[employment_base == 'Unemployed'] = 0

# 2. Financial Economics (Correlated & Skewed)
# Latent base wealth factor
wealth_factor = np.random.gamma(shape=2.5, scale=1.0, size=N)

# Income: Lognormal right-skewed with education and employment multipliers
edu_mult = {'High School': 0.8, 'Bachelor': 1.1, 'Master': 1.4, 'Doctorate': 1.8, 'Other': 0.9}
emp_mult = {'Salaried': 1.1, 'Self-Employed': 1.25, 'Freelance': 0.95, 'Retired': 0.7, 'Unemployed': 0.25}

base_income = 25000 + wealth_factor * 22000
mults = np.array([edu_mult[e] * emp_mult[m] for e, m in zip(education_base, employment_base)])
annual_income = (base_income * mults + np.random.normal(0, 5000, N)).clip(8000, 2500000).round(2)

# Monthly spend correlated with income
monthly_spend = (annual_income * np.random.uniform(0.02, 0.06, N) / 12 + np.random.normal(0, 150, N)).clip(50, 45000).round(2)

# Credit score: Normal distribution influenced by wealth and employment
base_credit = 680 + (wealth_factor - 2.5) * 45 + np.random.normal(0, 55, N)
credit_score = base_credit.clip(300, 850).round().astype(int)

# Debt correlated with income and credit score (lower credit -> higher debt ratio)
debt_ratio = np.random.beta(2, 5, N) * (1.5 - (credit_score - 300) / 700)
debt = (annual_income * debt_ratio.clip(0.02, 1.2)).clip(0, 500000).round(2)

# Loan Amount
loan_amount = (annual_income * np.random.choice([0.0, 0.1, 0.3, 0.5, 0.8], size=N, p=[0.3, 0.25, 0.25, 0.15, 0.05]) + np.random.normal(0, 2000, N)).clip(0, 750000).round(2)

# 3. Customer Engagement & Behavioral Metrics
cities = ['New York', 'Los Angeles', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 'San Antonio', 'San Diego']
city_base = np.random.choice(cities, size=N, p=[0.22, 0.18, 0.14, 0.12, 0.10, 0.09, 0.08, 0.07])

# Segment based on income and spend
customer_segment = np.where(
    annual_income > 160000, 'Platinum',
    np.where(annual_income > 95000, 'Gold',
    np.where(annual_income > 45000, 'Silver', 'Bronze'))
)

account_age_months = np.random.randint(1, 144, size=N)
num_transactions = (monthly_spend / np.random.uniform(40, 120, N)).clip(1, 250).round().astype(int)
avg_transaction_value = (monthly_spend / num_transactions).round(2)

customer_satisfaction = np.random.choice([1.0, 2.0, 3.0, 4.0, 5.0], size=N, p=[0.06, 0.12, 0.22, 0.40, 0.20])
support_calls = np.random.poisson(lam=np.where(customer_satisfaction <= 2, 4.5, 1.2), size=N).clip(0, 25)
late_payments = np.random.poisson(lam=np.where(credit_score < 580, 2.8, 0.3), size=N).clip(0, 12)

# Default Risk (Target): Logit model based on debt, credit score, late payments
default_logit = (
    -3.8
    + 0.000025 * debt
    - 0.0075 * (credit_score - 500)
    + 0.65 * late_payments
    + 0.15 * support_calls
    - 0.000015 * annual_income
)
default_prob = 1 / (1 + np.exp(-default_logit))
default_risk = np.random.binomial(1, default_prob.clip(0.005, 0.95))

# 4. Dates
base_signup = datetime(2021, 1, 1)
signup_date = [base_signup + timedelta(days=int(d)) for d in np.random.uniform(0, 1800, N)]
last_activity_date = [s + timedelta(days=int(np.random.uniform(5, 300))) for s in signup_date]

# Construct Master DataFrame
df_master = pd.DataFrame({
    'customer_id': customer_ids,
    'age': age_raw.astype(float),
    'gender': gender,
    'education': education_base,
    'employment_type': employment_base,
    'annual_income': annual_income,
    'monthly_spend': monthly_spend,
    'credit_score': credit_score.astype(float),
    'debt': debt,
    'loan_amount': loan_amount,
    'employment_years': employment_years.astype(float),
    'city': city_base,
    'customer_segment': customer_segment,
    'account_age_months': account_age_months,
    'num_transactions': num_transactions,
    'avg_transaction_value': avg_transaction_value,
    'customer_satisfaction': customer_satisfaction,
    'support_calls': support_calls,
    'late_payments': late_payments,
    'default_risk': default_risk,
    'signup_date': signup_date,
    'last_activity_date': last_activity_date
})

# Store true uncorrupted values for simulation benchmarking
true_annual_income = df_master['annual_income'].copy()
true_debt = df_master['debt'].copy()

# =========================================================================
# INJECT CONTROLLED DATA QUALITY ANOMALIES & MISSINGNESS MECHANISMS
# =========================================================================

# A. MCAR Injection: customer_satisfaction (14% missing) and city (5% missing)
mcar_mask_csat = np.random.rand(N) < 0.14
df_master.loc[mcar_mask_csat, 'customer_satisfaction'] = np.nan

mcar_mask_city = np.random.rand(N) < 0.05
df_master.loc[mcar_mask_city, 'city'] = np.nan

# B. MAR Injection: annual_income missingness dependent on employment_type
# Freelance/Self-Employed/Unemployed omit income much more frequently
mar_prob_map = {
    'Salaried': 0.04,
    'Self-Employed': 0.28,
    'Freelance': 0.35,
    'Retired': 0.12,
    'Unemployed': 0.40
}
mar_probs = df_master['employment_type'].map(mar_prob_map).values
mar_income_mask = np.random.rand(N) < mar_probs
df_master.loc[mar_income_mask, 'annual_income'] = np.nan

# C. MNAR Simulation Injection: debt missingness depends directly on true debt value
# Customers with severe debt (> $75k) hide debt due to stigma
mnar_debt_prob = np.where(true_debt > 75000, 0.45, 0.06)
mnar_debt_mask = np.random.rand(N) < mnar_debt_prob
df_master.loc[mnar_debt_mask, 'debt'] = np.nan

# D. Inconsistent Categorical Encodings (Typos, mixed case, whitespace)
inconsistent_emp_idx = np.random.choice(N, size=600, replace=False)
typo_emp_choices = ['Salaried ', 'salaried', 'SELF-EMPLOYED', 'Self-Emp', 'freelance', 'Unemployed ']
df_master.loc[inconsistent_emp_idx, 'employment_type'] = np.random.choice(typo_emp_choices, size=len(inconsistent_emp_idx))

inconsistent_edu_idx = np.random.choice(N, size=400, replace=False)
typo_edu_choices = ['Bach.', 'bachelor', 'Master ', 'PHD', 'Ph.D.']
df_master.loc[inconsistent_edu_idx, 'education'] = np.random.choice(typo_edu_choices, size=len(inconsistent_edu_idx))

# E. Impossible Measurement Errors (Data Entry Blunders)
err_age_idx = np.random.choice(N, size=45, replace=False)
df_master.loc[err_age_idx[:25], 'age'] = 250.0  # Impossible age
df_master.loc[err_age_idx[25:], 'age'] = -8.0   # Negative age

err_credit_idx = np.random.choice(N, size=40, replace=False)
df_master.loc[err_credit_idx[:20], 'credit_score'] = 999.0  # Bureau max is 850
df_master.loc[err_credit_idx[20:], 'credit_score'] = -15.0  # Bureau min is 300

err_loan_idx = np.random.choice(N, size=35, replace=False)
df_master.loc[err_loan_idx, 'loan_amount'] = -1200.0        # Negative loan balance

err_csat_idx = np.random.choice(df_master['customer_satisfaction'].dropna().index, size=30, replace=False)
df_master.loc[err_csat_idx, 'customer_satisfaction'] = 9.0  # Scale is 1 to 5

# Cross-column error: employment_years > age
err_exp_idx = np.random.choice(N, size=50, replace=False)
df_master.loc[err_exp_idx, 'employment_years'] = df_master.loc[err_exp_idx, 'age'] + 10.0

# F. Date Inconsistencies
err_date_idx = np.random.choice(N, size=60, replace=False)
# Chronological paradox: last activity before signup
for idx in err_date_idx[:35]:
    df_master.loc[idx, 'last_activity_date'] = df_master.loc[idx, 'signup_date'] - timedelta(days=120)
# Post-dated signup in the future (e.g. 2029)
for idx in err_date_idx[35:]:
    df_master.loc[idx, 'signup_date'] = datetime(2029, 6, 15)

# G. Injected Duplicates
# 120 Exact row duplicates
exact_dup_indices = np.random.choice(N, size=120, replace=False)
exact_duplicates = df_master.iloc[exact_dup_indices].copy()
df_master = pd.concat([df_master, exact_duplicates], ignore_index=True)

# 60 Entity duplicates (same customer_id, different record data)
entity_dup_indices = np.random.choice(N, size=60, replace=False)
entity_duplicates = df_master.iloc[entity_dup_indices].copy()
entity_duplicates['num_transactions'] += 5
entity_duplicates['monthly_spend'] += 250.0
df_master = pd.concat([df_master, entity_duplicates], ignore_index=True)

print(f"Master Dataset Generated Successfully: {df_master.shape[0]:,} rows x {df_master.shape[1]} columns")
print(f"Target Default Risk Rate: {df_master['default_risk'].mean():.2%}")
df_master.head(3)
"""))

    # Section 5: Missing Data Audit
    cells.append(('markdown', """---

## 5. REUSABLE MISSING DATA AUDIT ENGINE

Before initiating any imputation or modeling, a professional data scientist conducts a structured nullity audit. Relying solely on `df.info()` or basic counts is insufficient for large enterprise datasets.

A production-grade missing data audit must report:
1. **Missing Count**: Absolute frequency of missing cells.
2. **Missing Percentage**: Relative nullity proportion ($Missing / Total$).
3. **Observed Count**: Absolute frequency of valid entries.
4. **Cardinality (`n_unique`)**: Number of distinct values.
5. **Data Type (`dtype`)**: Storage representation.
6. **Nullity Severity Tier**: Categorized as `Complete` (0%), `Low` (<5%), `Moderate` (5-20%), `Substantial` (20-40%), or `Severe` (>40%).

Let us construct a clean, reusable function: `missing_data_report(df)`.
"""))

    cells.append(('code', """# Section 5: Missing Data Audit Function
def missing_data_report(df: pd.DataFrame) -> pd.DataFrame:
    \"\"\"
    Generates a comprehensive missing data audit for any pandas DataFrame.
    
    Parameters:
        df: Input pandas DataFrame
        
    Returns:
        Sorted DataFrame containing missing counts, percentages, unique values,
        and severity classifications.
    \"\"\"
    total_rows = len(df)
    missing_count = df.isna().sum()
    missing_pct = (missing_count / total_rows) * 100
    observed_count = total_rows - missing_count
    n_unique = df.nunique(dropna=True)
    dtypes = df.dtypes
    
    report = pd.DataFrame({
        'column': df.columns,
        'dtype': dtypes.values,
        'missing_count': missing_count.values,
        'missing_pct': missing_pct.values.round(2),
        'observed_count': observed_count.values,
        'n_unique': n_unique.values
    })
    
    # Severity classification
    conditions = [
        (report['missing_pct'] == 0),
        (report['missing_pct'] < 5.0),
        (report['missing_pct'] < 20.0),
        (report['missing_pct'] < 40.0),
        (report['missing_pct'] >= 40.0)
    ]
    tiers = ['Complete (0%)', 'Low (<5%)', 'Moderate (5-20%)', 'Substantial (20-40%)', 'Severe (>=40%)']
    report['severity_tier'] = np.select(conditions, tiers, default='Unknown')
    
    # Sort descending by missing percentage
    report = report.sort_values(by='missing_pct', ascending=False).reset_index(drop=True)
    return report

audit_summary = missing_data_report(df_master)
audit_summary
"""))

    # Section 6: Missingness Visualization
    cells.append(('markdown', """---

## 6. VISUALIZING MISSINGNESS DYNAMICS

While tabular reports provide exact metrics, **visualizing missingness reveals structural patterns, batch collection outages, and conditional clustering**.

In production and high-security environments, third-party libraries like `missingno` may not be installed or permitted. Here, we build custom visualizations using pure **Matplotlib and Seaborn**:
1. **Missingness Bar Chart**: Visualizes missing percentage across all columns with severity thresholds.
2. **Nullity Matrix (Sampled)**: A binary raster display of presence vs absence across rows, illustrating whether missingness occurs in contiguous bursts or scattered randomly.
3. **Nullity Co-occurrence Heatmap**: Evaluates how often pairs of features are missing simultaneously.
4. **Subgroup Missingness**: Compares income missingness across employment categories and debt missingness across customer tiers.
"""))

    cells.append(('code', """# Section 6: Custom Missingness Visualizations (Pure Matplotlib/Seaborn)
fig = plt.figure(figsize=(18, 14))

# 1. Bar Chart: Missing Percentage by Column
ax1 = plt.subplot(2, 2, 1)
missing_only = audit_summary[audit_summary['missing_pct'] > 0]
colors = ['#d9534f' if p > 15 else '#f0ad4e' if p > 5 else '#5bc0de' for p in missing_only['missing_pct']]
bars = ax1.barh(missing_only['column'], missing_only['missing_pct'], color=colors, edgecolor='black', alpha=0.85)
ax1.set_xlabel('Missing Percentage (%)', fontsize=11, fontweight='bold')
ax1.set_title('Column Missingness Breakdown', fontsize=12, fontweight='bold')
ax1.axvline(5.0, color='gray', linestyle='--', alpha=0.7, label='5% Low Threshold')
ax1.axvline(20.0, color='red', linestyle='--', alpha=0.7, label='20% Substantial Threshold')
ax1.legend(loc='lower right')
for bar in bars:
    ax1.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height()/2, f"{bar.get_width():.1f}%", va='center', fontsize=10)
ax1.invert_yaxis()

# 2. Nullity Matrix (Sample of 300 rows across missing columns)
ax2 = plt.subplot(2, 2, 2)
cols_with_nulls = missing_only['column'].tolist()
sample_null_matrix = df_master[cols_with_nulls].iloc[:300].isna().astype(int)
sns.heatmap(sample_null_matrix.T, cmap=['#2b5c8f', '#e74c3c'], cbar=False, ax=ax2, yticklabels=True)
ax2.set_title('Nullity Matrix (Sample of 300 Rows: Blue=Present, Red=Missing)', fontsize=12, fontweight='bold')
ax2.set_xlabel('Row Index (Sample)', fontsize=11)

# 3. Missingness by Employment Type (MAR Evidence)
ax3 = plt.subplot(2, 2, 3)
emp_missing = df_master.groupby('employment_type')['annual_income'].apply(lambda s: s.isna().mean() * 100).sort_values(ascending=False)
# Clean inconsistent labels for clear chart
emp_missing_clean = emp_missing[emp_missing.index.isin(['Freelance', 'Unemployed', 'Self-Employed', 'Retired', 'Salaried'])]
ax3.bar(emp_missing_clean.index, emp_missing_clean.values, color='#3498db', edgecolor='black', alpha=0.85)
ax3.set_ylabel('% Income Missing', fontsize=11, fontweight='bold')
ax3.set_title('MAR Evidence: Income Missingness by Employment Type', fontsize=12, fontweight='bold')
for i, v in enumerate(emp_missing_clean.values):
    ax3.text(i, v + 1, f"{v:.1f}%", ha='center', fontweight='bold', fontsize=10)

# 4. Missingness by Customer Segment
ax4 = plt.subplot(2, 2, 4)
seg_debt_missing = df_master.groupby('customer_segment')['debt'].apply(lambda s: s.isna().mean() * 100).reindex(['Bronze', 'Silver', 'Gold', 'Platinum'])
ax4.bar(seg_debt_missing.index, seg_debt_missing.values, color='#9b59b6', edgecolor='black', alpha=0.85)
ax4.set_ylabel('% Debt Missing', fontsize=11, fontweight='bold')
ax4.set_title('Debt Missingness by Customer Segment', fontsize=12, fontweight='bold')
for i, v in enumerate(seg_debt_missing.values):
    ax4.text(i, v + 0.5, f"{v:.1f}%", ha='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.show()
"""))

    # Section 7: Missingness Patterns & Nullity Correlation
    cells.append(('markdown', """---

## 7. MISSINGNESS PATTERNS & NULLITY CORRELATION

When multiple columns contain missing values, analyzing **co-occurrence patterns** is essential. Do missing values occur in isolation, or do whole blocks of features vanish together (e.g., during questionnaire abandonment or system ingestion crashes)?

### **Nullity Correlation (Phi Coefficient / Pearson Correlation)**
Let $M_A$ and $M_B$ be binary indicator variables where $M_A = 1$ if column $A$ is missing, and $0$ otherwise. The nullity correlation is the Pearson correlation between $M_A$ and $M_B$:
* **$r_{M_A, M_B} = +1$**: Variables $A$ and $B$ are **always missing together**.
* **$r_{M_A, M_B} = 0$**: Missingness in $A$ provides zero linear information about missingness in $B$ (independent missingness).
* **$r_{M_A, M_B} = -1$**: When $A$ is missing, $B$ is always observed, and vice versa.

> [!IMPORTANT]
> **Correlation Among Missing Indicators Does Not Prove Causality!**
> If `income_missing` has a correlation of $+0.35$ with `debt_missing`, this does **not** prove that omitting income *causes* borrowers to omit debt. It simply reveals that both omissions share a common underlying driver (e.g., customer financial sensitivity or questionnaire fatigue).
"""))

    cells.append(('code', """# Section 7: Missingness Correlation Matrix & Co-occurrence Analysis
# Create binary nullity indicator matrix for columns with missing values
nullity_df = df_master[['annual_income', 'debt', 'customer_satisfaction', 'city']].isna().astype(int)
nullity_df.columns = [f"{col}_missing" for col in nullity_df.columns]

# Compute Pearson correlation matrix among missingness indicators
nullity_corr = nullity_df.corr()

print("--- Nullity Correlation Matrix (Pearson / Phi-Coefficient) ---")
display(nullity_corr.round(3))

# Combinations of missingness
print("\\n--- Top Missingness Co-occurrence Combinations ---")
pattern_counts = nullity_df.value_counts().reset_index()
pattern_counts.columns = list(nullity_df.columns) + ['record_count']
pattern_counts['pct_of_total'] = (pattern_counts['record_count'] / len(nullity_df) * 100).round(2)
pattern_counts.head(8)
"""))

    # Section 8: Missingness Indicators
    cells.append(('markdown', """---

## 8. MISSINGNESS INDICATORS AS PREDICTIVE FEATURES

In standard machine learning practice, when an imputer fills a missing value with the median, **the fact that the value was missing is permanently erased**.

If missingness is MAR or MNAR, **the act of not providing the data is itself an informative behavioral signal**.
We capture this signal by appending a binary **Missingness Indicator**:

$$I_{missing} = \\begin{cases} 1 & \\text{if } x \\text{ is NaN} \\\\ 0 & \\text{if } x \\text{ is observed} \\end{cases}$$

### **When Missingness Indicators Are Beneficial:**
* **MNAR / Informative MAR**: The customer deliberately chose not to disclose sensitive attributes (e.g. debt, income, tax brackets).
* **Tree-based & Linear Models**: Allows linear models to fit an intercept offset for the missing cohort, and lets tree models split explicitly on nullity.
* **Scikit-Learn Integration**: `SimpleImputer(add_indicator=True)` or `sklearn.impute.MissingIndicator`.

### **When Missingness Indicators Are Risky or Harmful:**
1. **Target Leakage**: If data collection protocols changed (e.g., high-risk delinquent accounts were allowed to bypass income verification in an emergency program), the missingness indicator directly leaks the operational target!
2. **Operational Artifacts**: If a server bug in January dropped city data for 2 days, `city_missing=1` encodes IT server downtime, not consumer behavior. When deployed in production next year, that server bug will not recur, and the model will suffer distribution shift.
3. **Curse of Dimensionality / Sparsity**: Adding indicators for 50 sparse columns doubles feature space with little predictive lift.
"""))

    cells.append(('code', """# Section 8: Creating and Evaluating Missingness Indicators
# Create explicit missingness indicators
df_master['income_is_missing'] = df_master['annual_income'].isna().astype(int)
df_master['debt_is_missing'] = df_master['debt'].isna().astype(int)
df_master['csat_is_missing'] = df_master['customer_satisfaction'].isna().astype(int)

# Assess distribution of missing indicators
indicator_summary = pd.DataFrame({
    'Indicator': ['income_is_missing', 'debt_is_missing', 'csat_is_missing'],
    'Missing_Count': [df_master['income_is_missing'].sum(), df_master['debt_is_missing'].sum(), df_master['csat_is_missing'].sum()],
    'Missing_Rate': [df_master['income_is_missing'].mean(), df_master['debt_is_missing'].mean(), df_master['csat_is_missing'].mean()]
})
indicator_summary['Missing_Rate'] = (indicator_summary['Missing_Rate'] * 100).round(2).astype(str) + '%'
indicator_summary
"""))

    # Section 9: Missingness vs Target Analysis
    cells.append(('markdown', """---

## 9. MISSINGNESS VS TARGET: DIAGNOSING INFORMATIVE MISSINGNESS

Is missingness informative of customer default? We evaluate this by comparing the **empirical default rate** between the cohort with observed data versus the cohort with missing data.

$$\\text{Target Rate (Present)} = P(\\text{Default} = 1 \\mid M_j = 0)$$
$$\\text{Target Rate (Missing)} = P(\\text{Default} = 1 \\mid M_j = 1)$$

If $P(\\text{Default} \\mid M_j = 1) \\neq P(\\text{Default} \\mid M_j = 0)$, missingness is **statistically associated** with the business outcome.

> [!CAUTION]
> **Association With Target Does NOT Prove Causality!**
> Observing that customers who omit debt have a $28.5\\%$ default rate compared to $12.1\\%$ for those who disclose debt does **not** mean that omitting debt *causes* insolvency. Rather, severe financial distress is the common confounder driving both debt omission (stigma/evasion) and eventual default.
"""))

    cells.append(('code', """# Section 9: Empirical Association Between Missingness and Default Risk
from scipy.stats import chi2_contingency

def test_missingness_vs_target(df: pd.DataFrame, feature_name: pd.Series, indicator_name: str, target_col: str = 'default_risk'):
    contingency_tab = pd.crosstab(df[indicator_name], df[target_col])
    chi2, p_val, dof, _ = chi2_contingency(contingency_tab)
    
    rate_present = df.loc[df[indicator_name] == 0, target_col].mean() * 100
    rate_missing = df.loc[df[indicator_name] == 1, target_col].mean() * 100
    relative_risk = rate_missing / rate_present if rate_present > 0 else np.nan
    
    return {
        'Feature': feature_name,
        'Default Rate (Present)': f"{rate_present:.2f}%",
        'Default Rate (Missing)': f"{rate_missing:.2f}%",
        'Relative Risk Ratio': round(relative_risk, 2),
        'Chi2 Stat': round(chi2, 2),
        'p-value': f"{p_val:.2e}",
        'Informative Signal?': 'YES (p < 0.001)' if p_val < 0.001 else 'NO (p >= 0.05)'
    }

results = [
    test_missingness_vs_target(df_master, 'annual_income', 'income_is_missing'),
    test_missingness_vs_target(df_master, 'debt', 'debt_is_missing'),
    test_missingness_vs_target(df_master, 'customer_satisfaction', 'csat_is_missing')
]

informative_missing_df = pd.DataFrame(results)
print("=== ASSOCIATION BETWEEN MISSINGNESS AND DEFAULT RISK ===")
display(informative_missing_df)
"""))

    return cells
