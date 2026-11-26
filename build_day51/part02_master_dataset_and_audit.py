"""
part02_master_dataset_and_audit.py
Week 8 Day 51: Advanced Numerical Feature Engineering
Sections 3 to 5:
- Sec 3: Master Dataset Generation (100,000 observations, 19 numerical features, 1 target)
- Sec 4: Data Audit Framework (Reusable summary, quality, and skewness reporting functions)
- Sec 5: Baseline Model Benchmark (Logistic Regression & HistGradientBoosting on raw features)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CELL 5: Section 3 — Master Dataset Specification & Generation
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 3. Master Dataset: Industrial Credit Risk & Financial Behavior (100,000 Records)

To conduct rigorous, production-grade numerical feature engineering, we generate a synthetic benchmark dataset with **100,000 customer records** reflecting enterprise credit and banking behaviors.

### Data Generation Characteristics:
* **True Non-Linearities**:
  * Debt-to-income solvency ratio has an S-curve hazard effect.
  * Credit score exhibits exponential decay in default risk below 620, flattening above 740.
  * Late payments act as a multiplicative compounder on financial strain.
  * Severe interaction between annual income and total debt exposure.
* **Realistic Data Artifacts**:
  * High positive skewness in financial values (`annual_income`, `debt`, `account_balance`).
  * Zero inflation (`late_payments`, `complaints`, `discount_rate`, `debt`).
  * Heterogeneous measurement scales (from discount rates in $[0, 0.4]$ to annual incomes over $\$250,000$).
  * Natural correlation structures (annual vs. monthly income, transactions vs. monthly spend).
"""))

    # -------------------------------------------------------------------------
    # CELL 6: Master Dataset Generation Code
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Master Dataset Generation (N = 100,000)
import numpy as np
import pandas as pd
from scipy import stats

rng = np.random.default_rng(42)
N_SAMPLES = 100_000

print(f"Generating realistic enterprise credit dataset with N = {N_SAMPLES:,} observations...")

# 1. Demographics & Tenure
age = rng.integers(20, 72, size=N_SAMPLES)
employment_years = np.clip(np.round(rng.exponential(scale=6.5, size=N_SAMPLES) + (age - 20) * 0.15), 0, age - 18)
account_age_months = np.clip(np.round(rng.uniform(6, 240, size=N_SAMPLES)), 6, 240)

# 2. Income & Balance Distributions (Log-normal heavy tails)
annual_income = np.round(rng.lognormal(mean=10.8, sigma=0.65, size=N_SAMPLES), 2)  # Median ~49k, heavy right tail
annual_income = np.clip(annual_income, 12000.0, 450000.0)
monthly_income = np.round(annual_income / 12.0 + rng.normal(0, 150, size=N_SAMPLES), 2)
monthly_income = np.clip(monthly_income, 800.0, 40000.0)

# Monthly spend correlated with income, with occasional over-spenders
spend_prop = np.clip(rng.beta(a=3.0, b=4.0, size=N_SAMPLES) + rng.choice([0.0, 0.35], p=[0.92, 0.08], size=N_SAMPLES), 0.1, 1.4)
monthly_spend = np.round(monthly_income * spend_prop, 2)

# Account balance: zero-inflated log-normal
has_balance = rng.binomial(1, 0.88, size=N_SAMPLES)
account_balance = np.round(has_balance * rng.lognormal(mean=8.5, sigma=1.2, size=N_SAMPLES), 2)

# Debt and loan amounts
has_debt = rng.binomial(1, 0.82, size=N_SAMPLES)
debt = np.round(has_debt * rng.lognormal(mean=9.2, sigma=1.1, size=N_SAMPLES), 2)
has_loan = rng.binomial(1, 0.45, size=N_SAMPLES)
loan_amount = np.round(has_loan * rng.uniform(2000, 65000, size=N_SAMPLES), 2)

# Credit score: Mixture distribution centered around 680, bounds [300, 850]
cs_latent = rng.normal(680, 75, size=N_SAMPLES) - (debt / (annual_income + 1000.0)) * 60.0
credit_score = np.clip(np.round(cs_latent), 300, 850).astype(int)

# Behavioral counts (Poisson & Negative Binomial)
num_transactions = rng.poisson(lam=np.clip(monthly_spend / 80.0, 5, 120)).astype(int)
avg_transaction_value = np.round(np.where(num_transactions > 0, monthly_spend / np.maximum(num_transactions, 1), 0.0), 2)
support_calls = rng.poisson(lam=1.4, size=N_SAMPLES).astype(int)
late_payments = rng.negative_binomial(n=1, p=0.72, size=N_SAMPLES).astype(int)
complaints = rng.binomial(n=4, p=0.08, size=N_SAMPLES).astype(int)

# Relationship & Marketing
discount_rate = np.round(rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], p=[0.50, 0.20, 0.15, 0.08, 0.05, 0.02], size=N_SAMPLES), 2)
marketing_contacts = rng.poisson(lam=3.2, size=N_SAMPLES).astype(int)
products_owned = rng.integers(1, 7, size=N_SAMPLES)
customer_satisfaction = np.clip(np.round(rng.normal(7.2, 1.8, size=N_SAMPLES) - 0.4 * support_calls - 0.6 * complaints, 1), 1.0, 10.0)

# Categorical groupings for group-relative feature engineering
customer_segment = rng.choice(['Standard', 'Silver', 'Gold', 'Corporate', 'Student'], p=[0.45, 0.25, 0.15, 0.10, 0.05], size=N_SAMPLES)
city = rng.choice(['Metropolis', 'UrbanEast', 'WestCoast', 'Midwest', 'SouthBay'], p=[0.30, 0.25, 0.20, 0.15, 0.10], size=N_SAMPLES)

# 3. Ground Truth Non-Linear Target Generation (Default Risk)
dti_latent = (debt + loan_amount) / np.maximum(annual_income, 5000.0)
spend_burden_latent = monthly_spend / np.maximum(monthly_income, 300.0)
credit_risk_component = np.exp((650.0 - credit_score) / 75.0) / 10.0

logit_risk = (
    -3.8
    + 3.2 * np.tanh(dti_latent - 0.6)
    + 1.8 * credit_risk_component
    + 0.75 * late_payments
    + 1.4 * np.maximum(spend_burden_latent - 0.85, 0.0)
    + 0.000015 * (debt / (annual_income + 1000.0)) * debt
    - 0.006 * account_age_months
    - 0.03 * employment_years
    + 0.25 * complaints
    - 0.15 * (customer_satisfaction - 7.0)
)

default_prob = 1.0 / (1.0 + np.exp(-np.clip(logit_risk, -10.0, 10.0)))
default_risk = rng.binomial(1, default_prob)

# Assemble Master DataFrame
df_master = pd.DataFrame({
    'age': age,
    'annual_income': annual_income,
    'monthly_income': monthly_income,
    'monthly_spend': monthly_spend,
    'account_balance': account_balance,
    'debt': debt,
    'loan_amount': loan_amount,
    'credit_score': credit_score,
    'employment_years': employment_years,
    'account_age_months': account_age_months,
    'num_transactions': num_transactions,
    'avg_transaction_value': avg_transaction_value,
    'support_calls': support_calls,
    'late_payments': late_payments,
    'complaints': complaints,
    'discount_rate': discount_rate,
    'marketing_contacts': marketing_contacts,
    'products_owned': products_owned,
    'customer_satisfaction': customer_satisfaction,
    'customer_segment': customer_segment,
    'city': city,
    'default_risk': default_risk
})

print(f"Master Dataset Generated Successfully: Shape = {df_master.shape}")
print(f"Default Risk Target Incidence: {df_master['default_risk'].mean():.2%} ({df_master['default_risk'].sum():,} defaults)")
"""))

    # -------------------------------------------------------------------------
    # CELL 7: Section 4 — Data Audit Functions
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 4. Comprehensive Numerical Data Audit

Before engineering transformations, an engineer must audit the raw distributions. We implement three industrial audit functions:

1. `numerical_summary(df)`: Shape, memory, datatypes, and missing values.
2. `numerical_quality_report(df)`: Parametric (mean, std) and non-parametric (quantiles, IQR) measures, zero-inflation ratios, negative counts, and outlier counts.
3. `skewness_report(df)`: Fisher-Pearson skewness and excess kurtosis to detect heavy-tailed distributions demanding power/log transformations.
"""))

    # -------------------------------------------------------------------------
    # CELL 8: Implementation of Audit Functions
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Production-Grade Numerical Data Audit Functions
def numerical_summary(df: pd.DataFrame) -> pd.DataFrame:
    # Return high-level structural summary of dataframe columns
    summary_data = []
    for col in df.columns:
        summary_data.append({
            'Column': col,
            'Dtype': str(df[col].dtype),
            'Non_Null_Count': int(df[col].notna().sum()),
            'Null_Count': int(df[col].isna().sum()),
            'Null_Pct': float(df[col].isna().mean() * 100.0),
            'Unique_Values': int(df[col].nunique())
        })
    return pd.DataFrame(summary_data)

def numerical_quality_report(df: pd.DataFrame, num_cols: list = None) -> pd.DataFrame:
    # Compute exhaustive descriptive, boundary, zero-inflation, and outlier statistics
    if num_cols is None:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'default_risk' in num_cols:
            num_cols.remove('default_risk')
            
    reports = []
    for col in num_cols:
        series = df[col].dropna()
        n = len(series)
        q25 = float(series.quantile(0.25))
        q50 = float(series.median())
        q75 = float(series.quantile(0.75))
        iqr = q75 - q25
        lower_bound = q25 - 1.5 * iqr
        upper_bound = q75 + 1.5 * iqr
        outliers = int(((series < lower_bound) | (series > upper_bound)).sum())
        
        reports.append({
            'Feature': col,
            'Mean': float(series.mean()),
            'Std': float(series.std()),
            'Min': float(series.min()),
            'Q01': float(series.quantile(0.01)),
            'Q25': q25,
            'Median': q50,
            'Q75': q75,
            'Q99': float(series.quantile(0.99)),
            'Max': float(series.max()),
            'Zero_Pct': float((series == 0).mean() * 100.0),
            'Neg_Count': int((series < 0).sum()),
            'Outlier_Count': outliers,
            'Outlier_Pct': float(outliers / n * 100.0)
        })
    return pd.DataFrame(reports).round(3)

def skewness_report(df: pd.DataFrame, num_cols: list = None) -> pd.DataFrame:
    # Analyze Fisher-Pearson skewness and excess kurtosis to recommend transformations
    if num_cols is None:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if 'default_risk' in num_cols:
            num_cols.remove('default_risk')
            
    skew_data = []
    for col in num_cols:
        s = df[col].dropna()
        skew_val = float(stats.skew(s))
        kurt_val = float(stats.kurtosis(s))
        
        if abs(skew_val) < 0.5:
            rec = "Linear / Identity (Near Symmetric)"
        elif skew_val >= 0.5 and s.min() >= 0:
            rec = "Right Sked -> Log1p / Sqrt / Yeo-Johnson"
        elif skew_val <= -0.5:
            rec = "Left Skewed -> Reflection / Power Transform"
        else:
            rec = "Yeo-Johnson / Quantile"
            
        skew_data.append({
            'Feature': col,
            'Skewness': round(skew_val, 3),
            'Kurtosis': round(kurt_val, 3),
            'Min_Value': round(float(s.min()), 3),
            'Max_Value': round(float(s.max()), 3),
            'Recommendation': rec
        })
    return pd.DataFrame(skew_data).sort_values(by='Skewness', ascending=False)
"""))

    # -------------------------------------------------------------------------
    # CELL 9: Executing the Audit Functions
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Execute Data Audit
df_summary = numerical_summary(df_master)
print("Data Summary (First 10 Columns):")
print(df_summary.head(10).to_string(index=False))

print("\nTop 8 Most Skewed Features:")
df_skew = skewness_report(df_master)
print(df_skew.head(8).to_string(index=False))

print("\nNumerical Quality Report (Sample of 6 Key Features):")
df_quality = numerical_quality_report(df_master, num_cols=['annual_income', 'monthly_spend', 'debt', 'account_balance', 'credit_score', 'late_payments'])
print(df_quality.to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CELL 10: Visualizing Skewness Distribution
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Distribution Audit Chart (Matplotlib, single figure, default style)
fig = plt.figure(figsize=(9, 5))
plt.hist(df_master['annual_income'], bins=60, edgecolor='black', alpha=0.7)
plt.title('Raw Annual Income Distribution (Severe Right Skew)')
plt.xlabel('Annual Income ($)')
plt.ylabel('Observation Frequency')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CELL 11: Section 5 — Baseline Model Benchmark
    # -------------------------------------------------------------------------
    cells.append(('markdown', r"""## 5. Baseline Benchmark Model

To measure the true value of numerical feature engineering, we must establish a rigorous benchmark on **raw numerical features** prior to any feature creation.

### Experimental Protocol:
* **Train/Test Split**: 80% Training ($N=80,000$), 20% Test ($N=20,000$), stratified on `default_risk` (`random_state=42`).
* **Linear Model**: `LogisticRegression` with standard scaling.
* **Tree-Based Model**: `HistGradientBoostingClassifier` with native handling of raw scales.
* **Evaluation Metrics**:
  * Accuracy
  * Precision
  * Recall
  * F1-Score
  * ROC-AUC (Area Under Receiver Operating Characteristic)
  * PR-AUC (Average Precision / Area Under Precision-Recall Curve)
"""))

    # -------------------------------------------------------------------------
    # CELL 12: Train/Test Split & Baseline Training
    # -------------------------------------------------------------------------
    cells.append(('code', r"""# Baseline Train/Test Split & Benchmark
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score
)

# Define raw numerical feature set (19 features)
RAW_NUMERICAL_COLS = [
    'age', 'annual_income', 'monthly_income', 'monthly_spend',
    'account_balance', 'debt', 'loan_amount', 'credit_score',
    'employment_years', 'account_age_months', 'num_transactions',
    'avg_transaction_value', 'support_calls', 'late_payments',
    'complaints', 'discount_rate', 'marketing_contacts',
    'products_owned', 'customer_satisfaction'
]

X_raw = df_master[RAW_NUMERICAL_COLS].copy()
y = df_master['default_risk'].values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_raw, y, test_size=0.20, random_state=42, stratify=y
)

print(f"Dataset split: Train = {X_train_raw.shape[0]:,} rows, Test = {X_test_raw.shape[0]:,} rows")

def evaluate_predictions(y_true, y_pred_prob, threshold=0.5) -> dict:
    # Calculate standard binary classification metrics
    y_pred = (y_pred_prob >= threshold).astype(int)
    return {
        'Accuracy': float(accuracy_score(y_true, y_pred)),
        'Precision': float(precision_score(y_true, y_pred, zero_division=0)),
        'Recall': float(recall_score(y_true, y_pred, zero_division=0)),
        'F1_Score': float(f1_score(y_true, y_pred, zero_division=0)),
        'ROC_AUC': float(roc_auc_score(y_true, y_pred_prob)),
        'PR_AUC': float(average_precision_score(y_true, y_pred_prob))
    }

# 1. Baseline Logistic Regression (Standardized)
scaler_baseline = StandardScaler()
X_train_raw_scaled = scaler_baseline.fit_transform(X_train_raw)
X_test_raw_scaled = scaler_baseline.transform(X_test_raw)

baseline_lr = LogisticRegression(max_iter=300, random_state=42)
baseline_lr.fit(X_train_raw_scaled, y_train)
lr_raw_prob = baseline_lr.predict_proba(X_test_raw_scaled)[:, 1]
baseline_lr_metrics = evaluate_predictions(y_test, lr_raw_prob)

# 2. Baseline Tree Model (HistGradientBoosting)
baseline_hgb = HistGradientBoostingClassifier(max_iter=100, random_state=42)
baseline_hgb.fit(X_train_raw, y_train)
hgb_raw_prob = baseline_hgb.predict_proba(X_test_raw)[:, 1]
baseline_hgb_metrics = evaluate_predictions(y_test, hgb_raw_prob)

# Store baseline results
baseline_results = pd.DataFrame([
    {'Model': 'Baseline Logistic Regression (Raw Features)', **baseline_lr_metrics},
    {'Model': 'Baseline HistGradientBoosting (Raw Features)', **baseline_hgb_metrics}
])

print("\n--- BASELINE BENCHMARK PERFORMANCE (RAW FEATURES) ---")
print(baseline_results.round(4).to_string(index=False))
"""))

    return cells
