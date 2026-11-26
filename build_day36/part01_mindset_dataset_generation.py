"""
part01_mindset_dataset_generation.py - Sections 1 to 7 for Week 6 Day 36
NumPy for Real-World Data Science — Statistics, Simulation, Feature Engineering, EDA & NumPy/Pandas Integration
"""

def get_cells():
    cells = []

    # Title & Roadmap
    cells.append(('markdown', """# WEEK 6 — DAY 36
## Phase 4: Data Analysis with Python
# NumPy for Real-World Data Science — Statistics, Simulation, Feature Engineering, EDA & NumPy/Pandas Integration

---

### Course Roadmap Context
* **Weeks 1–2:** Python Programming Foundations, Data Structures, OOP, Functional Patterns
* **Weeks 3–4:** Mathematics for Data Science — Probability, Statistics, Linear Algebra, Calculus
* **Week 5:** SQL Mastery — Analytical Queries, Window Functions, Recursive CTEs & Database Performance
* **Week 6 (Current):** **Phase 4 Launch — Numerical Computing with NumPy**
  * **Day 34:** NumPy Fundamentals — Architecture, Memory Model, ndarray, Axis, Basic Indexing & Vectorization
  * **Day 35:** Advanced NumPy — Strides, Advanced Indexing, Einsum, SIMD Vectorization & Memory Layouts
  * **Day 36 (Today):** **NumPy for Real-World Data Science — Statistics, Outliers, Distributions, Feature Engineering, Monte Carlo, A/B Simulation & Production Pipelines**
* **Weeks 7–8:** Pandas for Data Manipulation, Time Series & Feature Analytics
* **Weeks 9–26:** Machine Learning, Deep Learning, MLOps & Production AI Systems

---
"""))

    # Learning Objectives
    cells.append(('markdown', """## 1. Day 36 Learning Objectives

Today marks a critical developmental transition in your career as a Data Scientist and AI Engineer.
Yesterday in Day 35, you analyzed NumPy from an **engineering and systems perspective** (strides, memory contiguity, C vs. Fortran ordering, SIMD execution, and `np.einsum`).

Today, you shift from **understanding NumPy functions** to **using NumPy as an analytical engine**. You will take raw, noisy, imperfect numerical arrays and execute the full end-to-end Data Science lifecycle using pure, vectorized NumPy:

$$\\text{Load Data} \\longrightarrow \\text{Inspect \\& Validate} \\longrightarrow \\text{Descriptive Stats} \\longrightarrow \\text{Distribution Analysis} \\longrightarrow \\text{Outlier Detection} \\longrightarrow \\text{Feature Engineering} \\longrightarrow \\text{Simulation \\& Inference} \\longrightarrow \\text{ML Pipeline}$$

### What You Will Master:
1. **The Data Science Mindset:** Translating low-level array operations into statistical evidence and business decisions.
2. **Realistic Synthetic Data Generation:** Generating complex, multi-feature business datasets with correlated features, non-linear relationships, skewed distributions, and injected noise.
3. **Data Inspection & Validation Frameworks:** Building automated numerical health checks without Pandas to detect NaNs, infinities, constant columns, and out-of-bound values.
4. **Comprehensive Descriptive Statistics:** Computing robust location and dispersion metrics, implementing Bessel's correction ($N-1$ vs. $N$), and computing quantiles ($P_1$ to $P_{99}$).
5. **Multi-Method Outlier Detection:** Implementing IQR fences, standard Z-scores, and robust Median Absolute Deviation (MAD) modified Z-scores.
6. **Distribution & Shape Analytics:** Computing sample skewness and excess kurtosis from scratch using standardized central moments.
7. **Correlation, Covariance & Association:** Constructing covariance and correlation matrices, diagnosing Pearson's limitations, and disproving causal fallacies.
8. **Vectorized Feature Engineering:** Engineering ratio metrics, customer health scores, interaction terms, and polynomial features purely with array broadcasting.
9. **Mathematical Transformations & Scaling:** Implementing $\\log(1+x)$, square root, Box-Cox concepts, Min-Max normalization, Z-score standardization, and Robust scaling.
10. **Numerical Binning & Ranking:** Converting continuous variables into ordinal bins via `np.digitize` and computing ordinal rankings with `np.argsort`.
11. **Monte Carlo Simulation & Laws of Probability:** Simulating stochastic systems, approximating $\\pi$, demonstrating the Law of Large Numbers (LLN) and the Central Limit Theorem (CLT).
12. **Statistical Inference & Bootstrap Resampling:** Constructing confidence intervals, implementing non-parametric bootstrap resampling, and computing standard errors.
13. **Vectorized Hypothesis Testing & A/B Experimentation:** Performing one-sample and two-sample Welch tests, simulating A/B test conversion funnels, and quantifying Type I and Type II errors.
14. **Data Leakage Prevention & ML Preprocessing:** Engineering strict train/test numerical pipelines where transformation statistics are fit strictly on training splits.
15. **NumPy + Pandas & Matplotlib Integration:** Bridging zero-copy NumPy buffers to Pandas DataFrames and rendering multi-panel analytical graphics.
"""))

    # Non-Repetition Rule & Pedagogical Contract
    cells.append(('markdown', """## 2. Non-Repetition Rule & Pedagogical Contract

### What We Will NOT Repeat:
* We will **not** spend time re-explaining basic Python loops, lists, dictionaries, or basic list comprehensions.
* We will **not** re-derive basic array slicing (`arr[1:5]`), simple shape reshaping (`arr.reshape(2, 3)`), or elementary broadcasting rules taught in Days 34 and 35.
* We will **not** show trivial `np.sum()` or `np.mean()` one-liners without immediate statistical, investigative, or business utility.

### The 9-Step Pedagogical Pattern
Every major technical section in this master notebook adheres to an uncompromising professional pattern:
```
Concept
  ↓
Why Data Scientists Use It
  ↓
Mathematical Formulation
  ↓
NumPy Vectorized Implementation
  ↓
Interpretation of Results
  ↓
Real-World Industrial Scenario
  ↓
Guided Practice Problem
  ↓
Verified Solution & Output
  ↓
Senior Staff Engineer Note
```
"""))

    # Data Science Mindset
    cells.append(('markdown', """## 3. The Data Science Mindset: From Syntax to Decisions

### 1. Concept
In software engineering, a library is a collection of utility functions. In Data Science, **NumPy is the foundational computational substrate** upon which all statistical reasoning, predictive modeling, and business decisions are built.

A novice programmer asks: *"What is the syntax for `np.percentile()`?"*
A Senior Data Scientist asks: *"What does the 90th percentile of monthly customer spending tell executive leadership about our revenue concentration and churn risk?"*

### 2. The 5-Stage Data Science Inference Loop
Every numerical operation you execute must map through five distinct layers of abstraction:

```
[1. NumPy Function]        np.quantile(spending, 0.90)
        ↓
[2. Numerical Operation]   Sorts 10,000 floats, interpolates value at index 9000 -> $1,420.50
        ↓
[3. Statistical Meaning]   90% of customers spend <= $1,420.50/month; 10% spend > $1,420.50/month
        ↓
[4. Business Meaning]      The top decile generates 46% of total company gross merchandise volume
        ↓
[5. Strategic Decision]    Launch a dedicated VIP concierge tier to protect this 10% from churn
```

### 3. Concrete Scenario: Evaluating Marketing Campaigns
Suppose a growth team tests two customer acquisition channels (Channel A and Channel B).
* If you merely calculate `np.mean(spend_A)` and `np.mean(spend_B)` and see that Channel B is $12 higher, you might double the budget on Channel B.
* But if you check `np.median()`, `np.std()`, and detect heavy positive skewness with extreme outliers, you discover that Channel B's mean is inflated by three massive corporate accounts, while 75% of Channel B's retail customers spend less than Channel A.
* NumPy gives you the power to dissect distributions, detect anomalies, quantify uncertainty, and prevent multi-million dollar business blunders.
"""))

    # Environment Setup
    cells.append(('code', """# Environment Setup & Reproducibility Verification
import sys
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Verify library versions
print("=" * 70)
print(f"Python Executable : {sys.executable}")
print(f"Python Version    : {sys.version.split()[0]}")
print(f"NumPy Version     : {np.__version__}")
print(f"Pandas Version    : {pd.__version__}")
print("=" * 70)

# Configure Matplotlib styling for professional publication quality
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 10
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['figure.titlesize'] = 14

# Modern random generator instance with fixed seed for guaranteed reproducibility
SEED = 42
rng = np.random.default_rng(SEED)
print(f"Initialized PCG64 Random Generator with Seed = {SEED}")
"""))

    # Section 4: Dataset Generation
    cells.append(('markdown', """## 4. Synthetic Customer Business Dataset Generation

### 1. Concept & Rationale
In real-world enterprise data science, clean, textbook-perfect Gaussian distributions do not exist. Real customer data contains:
1. **Multi-collinearity:** Income and monthly spending are positively correlated.
2. **Heavy Skewness:** Income and spending follow log-normal or power-law distributions.
3. **Disparate Physical Scales:** Age spans $[18, 80]$, income spans $[15\\text{k}, 300\\text{k}]$, credit score spans $[300, 850]$, satisfaction spans $[1, 10]$.
4. **Missing Values (`NaN`):** Users drop off questionnaires, logging pipelines fail, sensors disconnect.
5. **Extreme Anomalies (Outliers):** Billionaires, bots, fraud rings, and data entry typos.
6. **Discrete / Categorical Encodings:** Tier ratings represented as integers.

### 2. Dataset Schema (10,000 Observations)
We will generate a matrix $X \\in \\mathbb{R}^{10000 \\times 8}$ and target vector $y \\in \\mathbb{R}^{10000}$:

| Feature Index | Column Name | Statistical Distribution | Theoretical Domain | Business Meaning |
| :--- | :--- | :--- | :--- | :--- |
| 0 | `customer_age` | Truncated Normal | $[18, 80]$ years | Customer demographic age |
| 1 | `annual_income` | Log-Normal + Multiplier | $[15\\text{k}, 350\\text{k}]$ USD | Customer purchasing capacity |
| 2 | `monthly_spending` | Correlated with Income + Gamma | $[10, 5000]$ USD | Actual platform spend |
| 3 | `purchase_frequency` | Poisson | $[0, 50]$ orders/yr | Customer transaction cadence |
| 4 | `credit_score` | Left-Skewed Beta / Normal | $[300, 850]$ points | Financial creditworthiness |
| 5 | `website_visits` | Correlated with Frequency | $[0, 150]$ visits/yr | Platform engagement level |
| 6 | `customer_tenure` | Uniform | $[0.1, 12.0]$ years | Relationship longevity |
| 7 | `satisfaction_score` | Binomial / Discrete | $[1, 10]$ points | Customer CSAT / NPS score |
| Target | `customer_lifetime_value` | Non-linear composite | $[100, 50000]$ USD | Target: Long-term account value |

Let us write the complete vectorized generator using `np.random.default_rng(42)`.
"""))

    cells.append(('code', """# Vectorized Generation of Synthetic Enterprise Customer Dataset
def generate_customer_dataset(n_samples=10000, seed=42):
    \"\"\"
    Generates a realistic enterprise customer dataset with non-linear relationships,
    realistic noise, outliers, skewness, and missing values.
    
    Returns:
        X (np.ndarray): Shape (n_samples, 8) feature matrix (float64)
        y (np.ndarray): Shape (n_samples,) target vector (customer_lifetime_value)
        feature_names (list): List of feature names
    \"\"\"
    local_rng = np.random.default_rng(seed)
    
    # 1. Customer Age: Gaussian centered at 41, clipped between 18 and 80
    age = local_rng.normal(loc=41.5, scale=12.5, size=n_samples)
    age = np.clip(age, 18.0, 80.0)
    
    # 2. Annual Income: Log-Normal distribution (right-skewed)
    # Median ~$58,000, long right tail extending to $300k+
    log_income = local_rng.normal(loc=10.95, scale=0.45, size=n_samples)
    income = np.exp(log_income)
    
    # 3. Monthly Spending: Strongly correlated with income + gamma noise + outliers
    base_spending_prop = local_rng.beta(a=2.0, b=15.0, size=n_samples)  # Spend 5% - 20% of monthly income
    monthly_spending = (income / 12.0) * base_spending_prop + local_rng.gamma(shape=2.0, scale=35.0, size=n_samples)
    monthly_spending = np.clip(monthly_spending, 15.0, None)
    
    # 4. Purchase Frequency: Poisson distributed with lambda proportional to engagement
    lambda_freq = 4.0 + 12.0 * (monthly_spending / (np.percentile(monthly_spending, 90) + 1e-5))
    purchase_frequency = local_rng.poisson(lam=np.clip(lambda_freq, 1.0, 45.0)).astype(np.float64)
    
    # 5. Credit Score: 300 to 850, mixture of Gaussian and Beta
    credit_base = local_rng.normal(loc=680.0, scale=65.0, size=n_samples)
    credit_score = np.clip(credit_base, 300.0, 850.0)
    
    # 6. Website Visits: Correlated with frequency + negative binomial noise
    website_visits = purchase_frequency * local_rng.uniform(1.8, 4.2, size=n_samples) + local_rng.integers(1, 15, size=n_samples)
    
    # 7. Customer Tenure: Uniform between 0.2 and 10.0 years
    customer_tenure = local_rng.uniform(0.2, 10.0, size=n_samples)
    
    # 8. Satisfaction Score: 1 to 10 integer rating
    # Tendency toward positive (6-9) with some unsatisfied customers
    csat_raw = local_rng.binomial(n=9, p=0.74, size=n_samples) + 1.0
    satisfaction_score = csat_raw.astype(np.float64)
    
    # Intentionally Inject 25 Extreme Outliers into Monthly Spending (Whales / Data Anomalies)
    outlier_indices = local_rng.choice(n_samples, size=25, replace=False)
    monthly_spending[outlier_indices] = monthly_spending[outlier_indices] * local_rng.uniform(6.0, 12.0, size=25)
    
    # Intentionally Inject 15 Fraud / Bot Outliers into Website Visits
    bot_indices = local_rng.choice(n_samples, size=15, replace=False)
    website_visits[bot_indices] = local_rng.uniform(250.0, 600.0, size=15)
    
    # Stack Features into Matrix X
    X = np.column_stack([
        age, income, monthly_spending, purchase_frequency,
        credit_score, website_visits, customer_tenure, satisfaction_score
    ])
    feature_names = [
        "customer_age", "annual_income", "monthly_spending", "purchase_frequency",
        "credit_score", "website_visits", "customer_tenure", "satisfaction_score"
    ]
    
    # Target: Customer Lifetime Value (CLV)
    # Realistic complex formula: annual spend * tenure factor * satisfaction multiplier + margin noise
    clv = (monthly_spending * 12.0) * (0.8 + 0.15 * np.log1p(customer_tenure)) * (0.5 + 0.05 * satisfaction_score)
    clv += local_rng.normal(loc=0.0, scale=250.0, size=n_samples)
    y = np.clip(clv, 50.0, None)
    
    # Intentionally Inject Missing Values (NaN) to Simulate Real-World Data Quality Issues
    # 3.5% missing in annual_income
    nan_income = local_rng.choice(n_samples, size=int(0.035 * n_samples), replace=False)
    X[nan_income, 1] = np.nan
    
    # 2.0% missing in monthly_spending
    nan_spending = local_rng.choice(n_samples, size=int(0.020 * n_samples), replace=False)
    X[nan_spending, 2] = np.nan
    
    # 1.5% missing in website_visits
    nan_visits = local_rng.choice(n_samples, size=int(0.015 * n_samples), replace=False)
    X[nan_visits, 5] = np.nan
    
    return X, y, feature_names

# Execute generation
raw_X, raw_y, feature_names = generate_customer_dataset(n_samples=10000, seed=42)

print("DATASET GENERATION COMPLETE:")
print(f"  * Feature Matrix X Shape : {raw_X.shape} (Observations x Features)")
print(f"  * Target Vector y Shape  : {raw_y.shape}")
print(f"  * Data Type (dtype)      : {raw_X.dtype}")
print(f"  * Memory Consumption     : {raw_X.nbytes / 1024:.2f} KB")
print(f"  * Feature Column Names   : {feature_names}")
"""))

    # Section 5: Dataset Inspection with NumPy
    cells.append(('markdown', """## 5. Dataset Inspection with Pure NumPy

### 1. Why Inspect Before Modeling?
When working with pure numerical matrices without a tabular library like Pandas, you cannot simply call `df.info()` or `df.describe()`. A Data Scientist must query the array's raw memory buffer using core NumPy routines:
* `np.isnan(X)`: Identifies missing entries where arithmetic would propagate `NaN`.
* `np.isinf(X)`: Identifies divide-by-zero or numerical overflow artifacts ($+\\infty, -\\infty$).
* `np.isfinite(X)`: Verifies that numbers are valid real values.
* `np.nanmin()`, `np.nanmax()`: Extreme range boundaries ignoring missing entries.
* `np.nanmean()`, `np.nanmedian()`: Center of mass ignoring missing entries.

### 2. Understanding `NaN` Propagation
In IEEE 754 floating-point arithmetic, any operation involving `NaN` evaluates to `NaN`:
$$1.0 + \\text{NaN} = \\text{NaN}, \\quad \\frac{\\sum_{i=1}^n x_i}{n} = \\text{NaN} \\quad (\\text{if any } x_i = \\text{NaN})$$
Standard `np.mean(X, axis=0)` will fail completely on columns with even a single missing value. We must use `np.nanmean()` or explicitly masked boolean views.
"""))

    cells.append(('code', """# Vectorized Numerical Inspection without Pandas
print("=" * 80)
print("PURE NUMPY ENTERPRISE DATASET INSPECTION REPORT")
print("=" * 80)

n_rows, n_cols = raw_X.shape
total_elements = raw_X.size
total_nans = np.sum(np.isnan(raw_X))
total_infs = np.sum(np.isinf(raw_X))
total_finite = np.sum(np.isfinite(raw_X))

print(f"Total Rows (Observations)   : {n_rows:,}")
print(f"Total Columns (Features)    : {n_cols}")
print(f"Total Cells (Elements)      : {total_elements:,}")
print(f"Missing Values (NaNs)       : {total_nans:,} ({total_nans / total_elements * 100:.2f}%)")
print(f"Infinite Values (±Inf)      : {total_infs}")
print(f"Valid Finite Values         : {total_finite:,} ({total_finite / total_elements * 100:.2f}%)")
print("-" * 80)

# Column-by-Column Fast Vectorized Inspection Table
header = f"{'Index':<5} | {'Feature Name':<20} | {'NaNs':<7} | {'NaN %':<7} | {'Min':<10} | {'Max':<12} | {'Mean':<12} | {'Median':<12}"
print(header)
print("-" * len(header))

for j in range(n_cols):
    col = raw_X[:, j]
    nan_count = np.sum(np.isnan(col))
    nan_pct = (nan_count / n_rows) * 100.0
    c_min = np.nanmin(col)
    c_max = np.nanmax(col)
    c_mean = np.nanmean(col)
    c_median = np.nanmedian(col)
    
    print(f"{j:<5} | {feature_names[j]:<20} | {nan_count:<7} | {nan_pct:<6.2f}% | {c_min:<10.2f} | {c_max:<12.2f} | {c_mean:<12.2f} | {c_median:<12.2f}")

print("=" * 80)
"""))

    # Section 6: Data Validation Framework
    cells.append(('markdown', """## 6. Numerical Data Validation Framework

### 1. Concept: Building Production Data Quality Gates
A Machine Learning model or analytical pipeline should **never** ingest raw numerical data without a rigorous validation gate. Silent data corruption (e.g., negative ages, negative incomes, divide-by-zero infinities, or constant zero-variance features) causes model weights to diverge, gradients to explode, or production dashboards to display nonsensical figures.

We will engineer a production-ready, reusable validation function:
```python
def validate_numeric_data(X, feature_names=None, bounds=None, non_negative_cols=None):
    ...
```

### 2. Validation Checks Implemented:
1. **Dimension Check:** Verifies that $X$ is strictly 2-dimensional ($N \\times P$).
2. **Missingness Threshold:** Flags columns where missing values exceed acceptable tolerances.
3. **Finite Check:** Detects any $\\pm\\infty$ values.
4. **Physical Domain Violations:** Enforces non-negativity where negative values are impossible (e.g., age, income, visits).
5. **Bounded Constraints:** Verifies bounded variables (e.g., `satisfaction_score` $\\in [1, 10]$, `credit_score` $\\in [300, 850]$).
6. **Zero-Variance / Constant Column Detection:** Identifies columns with $\\sigma^2 \\approx 0$ that provide zero predictive information.
7. **Near-Zero Variance Detection:** Identifies columns where $> 99.5\\%$ of values are identical.
"""))

    cells.append(('code', """# Reusable Production-Grade NumPy Numerical Validation Framework
def validate_numeric_data(X, feature_names=None, bounds=None, non_negative_cols=None, max_nan_pct=10.0):
    \"\"\"
    Performs comprehensive numerical validation on a 2D NumPy feature matrix.
    
    Parameters:
        X (np.ndarray): 2D float array (n_samples, n_features)
        feature_names (list): Column names (optional)
        bounds (dict): Mapping of col_idx -> (min_allowed, max_allowed)
        non_negative_cols (list): Indices of columns that cannot have negative values
        max_nan_pct (float): Maximum permissible missingness percentage
        
    Returns:
        is_valid (bool): True if all critical checks pass, False if critical violations exist
        report (dict): Detailed diagnostic breakdown of issues found
    \"\"\"
    if not isinstance(X, np.ndarray):
        raise TypeError(f"Expected numpy ndarray, got {type(X).__name__}")
    
    if X.ndim != 2:
        raise ValueError(f"Expected 2D array (n_samples, n_features), got shape {X.shape}")
        
    n_samples, n_features = X.shape
    if feature_names is None:
        feature_names = [f"feat_{j}" for j in range(n_features)]
    elif len(feature_names) != n_features:
        raise ValueError(f"Length of feature_names ({len(feature_names)}) != n_features ({n_features})")
        
    issues = {
        "critical_errors": [],
        "warnings": [],
        "column_summaries": {}
    }
    
    # 1. Check for Infinities
    inf_mask = np.isinf(X)
    total_infs = np.sum(inf_mask)
    if total_infs > 0:
        col_infs = np.sum(inf_mask, axis=0)
        for j, c in enumerate(col_infs):
            if c > 0:
                issues["critical_errors"].append(
                    f"Column '{feature_names[j]}' contains {c} infinite (±inf) values!"
                )
                
    # 2. Check Missing Values (NaN)
    nan_mask = np.isnan(X)
    col_nans = np.sum(nan_mask, axis=0)
    for j, c in enumerate(col_nans):
        nan_pct = (c / n_samples) * 100.0
        if nan_pct > max_nan_pct:
            issues["critical_errors"].append(
                f"Column '{feature_names[j]}' has {nan_pct:.2f}% missing values (exceeds threshold of {max_nan_pct}%)."
            )
        elif nan_pct > 0:
            issues["warnings"].append(
                f"Column '{feature_names[j]}' contains {c} ({nan_pct:.2f}%) missing values."
            )
            
    # 3. Non-Negative Constraints
    if non_negative_cols is not None:
        for j in non_negative_cols:
            col_valid = X[~nan_mask[:, j], j]
            if np.any(col_valid < 0):
                neg_count = np.sum(col_valid < 0)
                issues["critical_errors"].append(
                    f"Column '{feature_names[j]}' has {neg_count} illegal negative values (minimum = {np.min(col_valid):.2f})!"
                )
                
    # 4. Domain Bounds Constraints
    if bounds is not None:
        for j, (low, high) in bounds.items():
            col_valid = X[~nan_mask[:, j], j]
            out_of_bounds = (col_valid < low) | (col_valid > high)
            if np.any(out_of_bounds):
                oob_count = np.sum(out_of_bounds)
                issues["critical_errors"].append(
                    f"Column '{feature_names[j]}' has {oob_count} values outside expected domain [{low}, {high}]!"
                )
                
    # 5. Variance & Degeneracy Check (Constant Columns)
    for j in range(n_features):
        col_valid = X[~nan_mask[:, j], j]
        if len(col_valid) > 1:
            col_var = np.var(col_valid)
            if col_var == 0.0 or np.isnan(col_var):
                issues["critical_errors"].append(
                    f"Column '{feature_names[j]}' has ZERO variance (constant feature)."
                )
            elif col_var < 1e-6:
                issues["warnings"].append(
                    f"Column '{feature_names[j]}' has near-zero variance ({col_var:.2e})."
                )
                
    is_valid = len(issues["critical_errors"]) == 0
    return is_valid, issues

# Execute Validation on Our Raw Generated Customer Dataset
bounds_spec = {
    0: (18.0, 100.0),    # age between 18 and 100
    4: (300.0, 850.0),   # credit score between 300 and 850
    7: (1.0, 10.0)       # satisfaction score between 1 and 10
}
non_neg = [0, 1, 2, 3, 4, 5, 6, 7]  # None of our features can physically be negative

valid_flag, report = validate_numeric_data(
    raw_X, 
    feature_names=feature_names, 
    bounds=bounds_spec, 
    non_negative_cols=non_neg, 
    max_nan_pct=5.0
)

print(f"Validation Result: {'PASSED (Data is sound)' if valid_flag else 'FAILED (Critical errors found)'}")
print(f"Critical Errors Found : {len(report['critical_errors'])}")
print(f"Warnings Logged       : {len(report['warnings'])}")

if report['warnings']:
    print("\\nLogged Warnings:")
    for w in report['warnings']:
        print(f"  [!] {w}")
"""))

    return cells
