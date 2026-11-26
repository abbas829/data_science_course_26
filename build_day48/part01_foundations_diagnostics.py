"""
part01_foundations_diagnostics.py
Sections 1 - 7:
- Section 1: Day 48 Learning Objectives & Curriculum Context
- Section 2: Feature Transformation vs Feature Scaling
- Section 3: Master Dataset (50,000 observations, 14 numerical features, 4 categorical, 1 target)
- Section 4: Distribution Diagnostics (numerical_distribution_report reusable function)
- Section 5: Skewness & Kurtosis (theory, formulas, Fisher-Pearson, heuristics vs laws)
- Section 6: Distribution Visualization (Histogram, KDE, Boxplot, ECDF)
- Section 7: Why Transform Features? (7 practical reasons, trees vs parametric)
"""

def get_cells():
    cells = []

    # Markdown: Title & Executive Overview
    cells.append(('markdown', """# Week 7 — Day 48: Advanced Feature Transformation, Distribution Correction & Scaling
## Phase 5: Data Preprocessing | 26-Week Data Science & AI Curriculum

---

### **Executive Overview & Curriculum Context**
Welcome to **Day 48** of the Data Science & AI Curriculum. On **Day 46 (Data Preprocessing Foundations)**, you mastered the baseline mechanics of preprocessing: train/test split isolation, simple imputation, standard one-hot encoding, and introductory scaling. On **Day 47 (Advanced Missing Data & Outliers)**, you explored missingness mechanisms (MCAR, MAR, MNAR), multivariate imputation (KNN, MICE), and robust outlier detection (IQR, Z-score, Mahalanobis distance, Isolation Forest).

Today on **Day 48**, we take the next major leap in Phase 5: **Advanced Feature Transformation, Distribution Correction & Scaling**.

```text
Raw Numerical Features
        ↓
Understand Distribution (Mean, Median, Skewness, Kurtosis, ECDF)
        ↓
Measure Skewness & Asymmetry (Fisher-Pearson, Percentiles)
        ↓
Choose Transformation Strategy (Log1p, Sqrt, Power, Quantile)
        ↓
Correct Distribution Where Mathematically Appropriate
        ↓
Scale Features Safely (StandardScaler, MinMaxScaler, RobustScaler)
        ↓
Handle High-Cardinality & Rare Categories ("Other" Grouping, Frequency)
        ↓
Build Leakage-Safe ColumnTransformer Pipeline
        ↓
Validate Transformed Artifacts (Shapes, Ranges, Inverses)
        ↓
Compare Model Behavior Across Algorithmic Families (Linear, Distance, Trees)
```

---

## 1. Day 48 Learning Objectives

By the end of this intensive notebook, you will be able to:
1. **Distinguish Transformation from Scaling**: Clearly delineate between operations that change distribution shape versus operations that change numerical scale.
2. **Master Distribution Diagnostics**: Calculate and interpret mean, median, standard deviation, percentiles, skewness, and kurtosis using professional automated reporting.
3. **Understand Skewness Mathematically**: Distinguish positive (right) skew from negative (left) skew, evaluate sample estimator formulas, and treat thresholds as practical heuristics rather than universal dogma.
4. **Execute Core Non-linear Transformations**: Apply and compare `np.log`, `np.log1p`, `np.sqrt`, and reciprocal transformations, knowing exactly how to handle zero and negative values.
5. **Implement Power Transformations**: Deploy Scikit-Learn's `PowerTransformer` using both **Box-Cox** (strictly positive data) and **Yeo-Johnson** (positive, zero, and negative data).
6. **Master Quantile & Rank Transformations**: Utilize `QuantileTransformer` (uniform and normal targets) and analyze its critical trade-offs regarding metric distance destruction and extrapolation risks.
7. **Scale Features Appropriately**: Implement and contrast `StandardScaler`, `MinMaxScaler`, and `RobustScaler`, connecting robust scaling directly to Day 47 outlier mitigation.
8. **Analyze Algorithm Sensitivity**: Know mathematically why distance-based (KNN, K-Means), gradient-based (Logistic Regression, Neural Networks), and variance-based (PCA) models require scaling, while tree-based models (Decision Trees, Random Forest, XGBoost) remain invariant to monotonic scaling and transformations.
9. **Engineer Categorical Variables**: Group rare categorical levels into `"Other"`, implement leakage-free frequency encoding, safely conceptualize target encoding without leakage, and deploy `OneHotEncoder(handle_unknown="ignore")`.
10. **Build Production Leakage-Safe Pipelines**: Construct enterprise-grade `ColumnTransformer` and `Pipeline` architectures that fit exclusively on training data and guarantee consistent inference on unseen test batches.
11. **Validate & Invert Preprocessing**: Programmatically validate transformed matrices for shape integrity, range boundaries, and absence of NaNs/infinities, and accurately perform inverse transformations.
"""))

    # Markdown: Section 2
    cells.append(('markdown', """---
## 2. Feature Transformation vs Feature Scaling

A fundamental misconception among early data scientists is conflating **feature transformation** with **feature scaling**. While both modify numerical values, their mathematical objectives and geometric effects are completely distinct.

### Mathematical Definitions

#### 1. Feature Transformation: Changing the Shape / Distribution
Feature transformation applies a non-linear mathematical mapping $f(x)$ to alter the relative spacing between data points across the domain. It modifies the **shape**, **skewness**, and **relative density** of the probability distribution.
$$\\text{Transformation: } y = f(x), \\quad \\text{where } \\frac{d^2f}{dx^2} \\neq 0$$
* **Examples**: $\\ln(1 + x)$, $\\sqrt{x}$, $\\frac{1}{x}$, Box-Cox, Yeo-Johnson, QuantileTransformer.
* **Primary Objective**: Reduce skewness, compress long tails, linearize non-linear relationships, stabilize heteroscedastic variance, or map arbitrary distributions toward Gaussian or Uniform profiles.

#### 2. Feature Scaling: Changing the Range / Magnitude
Feature scaling applies an affine (linear) transformation $g(x) = a \\cdot x + b$ that shifts and stretches the feature without altering the underlying shape of the distribution. The skewness, relative spacing, and kurtosis remain mathematically identical.
$$\\text{Scaling: } z = \\frac{x - \\mu}{\\sigma} \\quad \\text{or} \\quad x_{\\text{scaled}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$
* **Examples**: `StandardScaler` (z-score), `MinMaxScaler`, `RobustScaler`.
* **Primary Objective**: Bring features of vastly different units (e.g., Annual Income in \\$100,000s vs Age in decades) to a comparable numerical scale so that distance metrics and gradient descent update steps are not dominated by large-scale features.

Let us demonstrate this difference empirically with Python code.
"""))

    # Code: Section 2 Demo
    cells.append(('code', """# Section 2: Empirical Demonstration - Transformation vs Scaling
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Set aesthetic styling
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams["figure.figsize"] = (12, 4)

# Generate a heavily right-skewed synthetic feature
np.random.seed(42)
raw_feature = np.random.exponential(scale=25.0, size=5000)

# 1. Scaling: StandardScaler (Linear affine transform)
scaler = StandardScaler()
scaled_feature = scaler.fit_transform(raw_feature.reshape(-1, 1)).flatten()

# 2. Transformation: Log1p (Non-linear distribution correction)
transformed_feature = np.log1p(raw_feature)

# Calculate summary statistics
demo_df = pd.DataFrame({
    "Raw Feature": [raw_feature.mean(), raw_feature.std(), pd.Series(raw_feature).skew()],
    "StandardScaled": [scaled_feature.mean(), scaled_feature.std(), pd.Series(scaled_feature).skew()],
    "Log1p Transformed": [transformed_feature.mean(), transformed_feature.std(), pd.Series(transformed_feature).skew()]
}, index=["Mean", "Std Dev", "Skewness"])

print("--- NUMERICAL COMPARISON: TRANSFORMATION VS SCALING ---")
display(demo_df.round(4))

# Plot comparisons
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

sns.histplot(raw_feature, kde=True, ax=axes[0], color="#1f77b4", bins=40)
axes[0].set_title(f"Raw Feature\\nSkewness: {pd.Series(raw_feature).skew():.2f}")
axes[0].set_xlabel("Value")

sns.histplot(scaled_feature, kde=True, ax=axes[1], color="#ff7f0e", bins=40)
axes[1].set_title(f"StandardScaled (Linear)\\nSkewness: {pd.Series(scaled_feature).skew():.2f} (UNCHANGED)")
axes[1].set_xlabel("Z-Score")

sns.histplot(transformed_feature, kde=True, ax=axes[2], color="#2ca02c", bins=40)
axes[2].set_title(f"Log1p Transformed (Non-Linear)\\nSkewness: {pd.Series(transformed_feature).skew():.2f} (CORRECTED)")
axes[2].set_xlabel("log(1 + x)")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 3 Master Dataset
    cells.append(('markdown', """---
## 3. Master Dataset: Enterprise Financial & Customer Portfolio

To ground all techniques in a rigorous, production-grade setting, we generate an end-to-end synthetic dataset containing **50,000 customer records**.

The dataset models an enterprise retail banking and lending platform. It intentionally features a rich taxonomy of probability distributions reflecting genuine customer behavior:

### Feature Distribution Taxonomy:
1. **Approximately Normal Variables**:
   * `age`: Customer age in years (Gaussian centered at 42, clipped to legal bounds [18, 80]).
   * `credit_score`: Fair Isaac / FICO style credit score (Gaussian centered at 680, clipped to [300, 850]).
2. **Right-Skewed Variables (Lognormal / Pareto / Gamma)**:
   * `annual_income`: Customer gross annual income (lognormal distribution, \\$18k to \\$500k+).
   * `monthly_spend`: Credit card / debit monthly expenditure (lognormal, correlated with income).
   * `account_balance`: Depository balance with positive skew, exact zeros, and negative overdrafts.
   * `loan_amount`: Principal requested for personal/mortgage debt (gamma distribution).
   * `customer_lifetime_value`: Historical accumulated margin (heavy lognormal).
   * `avg_transaction_value`: Mean purchase basket size (right-skewed lognormal).
3. **Discrete Count Variables (Poisson / Negative Binomial)**:
   * `transaction_count`: Number of monthly banking transactions (Poisson, $\\lambda=28$).
   * `website_visits`: Monthly digital banking portal logins (Poisson, $\\lambda=14$).
   * `support_calls`: Customer support inquiries (Poisson, $\\lambda=1.2$, heavily zero-inflated).
4. **Zero-Inflated Continuous Variable**:
   * `discount_amount`: Promotional discounts claimed (45% exact zeros, remainder exponential).
5. **Moderately Skewed Variable**:
   * `delivery_time`: Fulfillment duration for bank physical card/documents (lognormal).
6. **Heavy-Tailed Financial Variable**:
   * `debt`: Total outstanding obligations (Pareto power-law distribution with severe extreme right tails).
7. **Categorical Variables**:
   * `city`: Geographic location with 5 high-density metro areas, 5 secondary cities, and **40 rare rural/small towns** (high-cardinality challenge).
   * `employment_type`: `Salaried`, `Self-Employed`, `Freelance`, `Hourly`, `Retired`, `Unemployed`.
   * `customer_segment`: `Standard`, `Silver`, `Gold`, `Platinum`, `VIP`.
   * `product_category`: Primary banking product (`Credit Card`, `Mortgage`, `Auto Loan`, `Personal Loan`, `Wealth Management`, `Checking`).
8. **Supervised Target**:
   * `default_risk`: Binary indicator ($1 = \\text{Default}$, $0 = \\text{Good standing}$), generated via a true underlying logistic function incorporating non-linear interactions of `debt`, `credit_score`, `income`, `account_balance`, and `employment_type`.
"""))

    # Code: Section 3 Generate Master Dataset
    cells.append(('code', """# Section 3: Generating the Master Dataset (50,000 Observations)
import numpy as np
import pandas as pd

def generate_master_dataset(n_samples=50000, random_state=42):
    rng = np.random.default_rng(random_state)
    
    # 1. Approximately Normal Features
    age = np.clip(rng.normal(loc=42.0, scale=12.5, size=n_samples), 18, 80).round().astype(int)
    credit_score = np.clip(rng.normal(loc=680.0, scale=65.0, size=n_samples), 300, 850).round().astype(int)
    
    # 2. Right-Skewed Variables
    # Annual income: Lognormal distribution
    log_income = rng.normal(loc=11.0, scale=0.65, size=n_samples) # exp(11.0) ~ $60k median
    annual_income = np.round(np.exp(log_income), 2)
    
    # Monthly spend: Correlated with income + lognormal noise
    monthly_spend = np.round(np.exp(0.55 * np.log(annual_income) + rng.normal(loc=2.5, scale=0.4, size=n_samples)), 2)
    
    # Account balance: Right-skewed with ~3% negative overdrafts and ~5% zero balance
    raw_bal = np.exp(rng.normal(loc=8.8, scale=1.1, size=n_samples)) - 2500.0
    # Overdraft adjustment
    account_balance = np.round(raw_bal, 2)
    zero_mask = rng.uniform(0, 1, size=n_samples) < 0.05
    account_balance[zero_mask] = 0.0
    
    # Loan amount: Gamma distributed
    loan_amount = np.round(rng.gamma(shape=3.5, scale=6000.0, size=n_samples), 2)
    
    # Customer lifetime value: Lognormal
    customer_lifetime_value = np.round(np.exp(rng.normal(loc=9.2, scale=0.8, size=n_samples)), 2)
    
    # Average transaction value: Right-skewed
    avg_transaction_value = np.round(np.exp(rng.normal(loc=3.9, scale=0.55, size=n_samples)), 2)
    
    # 3. Discrete Count Variables
    transaction_count = rng.poisson(lam=28, size=n_samples)
    website_visits = rng.poisson(lam=14, size=n_samples)
    support_calls = rng.poisson(lam=1.2, size=n_samples)
    
    # 4. Zero-Inflated Continuous Variable
    has_discount = rng.uniform(0, 1, size=n_samples) > 0.45
    discount_amount = np.zeros(n_samples)
    discount_amount[has_discount] = np.round(rng.exponential(scale=45.0, size=has_discount.sum()), 2)
    
    # 5. Delivery Time (days)
    delivery_time = np.round(rng.lognormal(mean=1.2, sigma=0.45, size=n_samples), 1)
    
    # 6. Heavy-Tailed Financial Variable: Total Debt (Pareto distribution)
    # Pareto Type I with alpha=2.2 (heavy tail, finite mean, extreme outliers)
    debt = np.round((rng.pareto(a=2.2, size=n_samples) + 1.0) * 8500.0, 2)
    
    # 7. Categorical Features
    # City: 5 Major metros (65%), 5 Mid-tier (25%), 40 Rare rural/towns (10%)
    major_cities = ["New York", "Los Angeles", "Chicago", "Houston", "Phoenix"]
    mid_cities = ["Philadelphia", "San Antonio", "San Diego", "Dallas", "Austin"]
    rare_cities = [f"Town_{i:02d}" for i in range(1, 41)]
    
    city_pool = major_cities + mid_cities + rare_cities
    city_probs = ([0.18, 0.15, 0.12, 0.11, 0.09] + 
                  [0.06, 0.05, 0.05, 0.05, 0.04] + 
                  [0.10 / 40] * 40)
    city = rng.choice(city_pool, size=n_samples, p=city_probs)
    
    # Employment Type
    emp_types = ["Salaried", "Self-Employed", "Hourly", "Freelance", "Retired", "Unemployed"]
    emp_probs = [0.48, 0.18, 0.16, 0.08, 0.07, 0.03]
    employment_type = rng.choice(emp_types, size=n_samples, p=emp_probs)
    
    # Customer Segment
    segments = ["Standard", "Silver", "Gold", "Platinum", "VIP"]
    segment_probs = [0.52, 0.24, 0.14, 0.07, 0.03]
    customer_segment = rng.choice(segments, size=n_samples, p=segment_probs)
    
    # Product Category
    prod_categories = ["Credit Card", "Checking", "Personal Loan", "Auto Loan", "Mortgage", "Wealth Management"]
    prod_probs = [0.32, 0.28, 0.16, 0.11, 0.09, 0.04]
    product_category = rng.choice(prod_categories, size=n_samples, p=prod_probs)
    
    # 8. Supervised Target: Default Risk (Binary 0/1)
    # Log-odds computed from domain relationships:
    # High debt, low credit score, low income, low balance, and precarious employment elevate risk
    z = (
        - 0.012 * (credit_score - 680)
        + 0.000045 * (debt - 25000)
        - 0.000015 * (annual_income - 65000)
        - 0.000025 * (np.clip(account_balance, -2500, 50000))
        + 0.08 * (support_calls - 1.2)
        + 0.45 * (employment_type == "Unemployed")
        + 0.25 * (employment_type == "Freelance")
        - 0.35 * (employment_type == "Salaried")
        - 1.85 # baseline intercept
    )
    prob_default = 1.0 / (1.0 + np.exp(-z))
    default_risk = (rng.uniform(0, 1, size=n_samples) < prob_default).astype(int)
    
    df = pd.DataFrame({
        "age": age,
        "credit_score": credit_score,
        "annual_income": annual_income,
        "monthly_spend": monthly_spend,
        "account_balance": account_balance,
        "loan_amount": loan_amount,
        "debt": debt,
        "transaction_count": transaction_count,
        "avg_transaction_value": avg_transaction_value,
        "customer_lifetime_value": customer_lifetime_value,
        "website_visits": website_visits,
        "support_calls": support_calls,
        "discount_amount": discount_amount,
        "delivery_time": delivery_time,
        "city": city,
        "employment_type": employment_type,
        "customer_segment": customer_segment,
        "product_category": product_category,
        "default_risk": default_risk
    })
    return df

# Generate the 50,000 record dataset
df = generate_master_dataset(n_samples=50000, random_state=42)

print(f"Master Dataset Generated Successfully: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Target Distribution (default_risk):\\n{df['default_risk'].value_counts(normalize=True).round(4)}")
display(df.head(5))
"""))

    # Markdown: Section 4 Distribution Diagnostics
    cells.append(('markdown', """---
## 4. Distribution Diagnostics

Before blindly applying any mathematical transformation or scaling formula, a disciplined data scientist conducts a comprehensive **distribution diagnostic audit**. 

For every numerical feature, we systematically evaluate:
1. **Central Tendency**: Mean (sensitive to tails) vs Median ($50^{\\text{th}}$ percentile, robust).
2. **Dispersion**: Standard Deviation (std) vs Interquartile Range ($IQR = Q_3 - Q_1$).
3. **Range Boundaries**: Minimum and Maximum values.
4. **Sign Characteristics**: Presence of zeros ($x = 0$) and negative numbers ($x < 0$), which determine the mathematical validity of logarithms and power transformations.
5. **Higher-Order Moments**:
   * **Skewness** ($S$): Measures asymmetry about the mean.
   * **Excess Kurtosis** ($K$): Measures tail heaviness and propensity for extreme outliers relative to a normal distribution ($K_{\\text{normal}} = 0$).
6. **Detailed Quantiles**: $1^{\\text{st}}$, $5^{\\text{th}}$, $25^{\\text{th}}$, $50^{\\text{th}}$, $75^{\\text{th}}$, $95^{\\text{th}}$, and $99^{\\text{th}}$ percentiles to reveal compression zones.

Below is our reusable, enterprise-grade diagnostic function: `numerical_distribution_report(df)`.
"""))

    # Code: Section 4 Distribution Diagnostics Function
    cells.append(('code', """# Section 4: Reusable Numerical Distribution Diagnostic Function
import pandas as pd
import numpy as np

def numerical_distribution_report(data_df):
    \"\"\"
    Generates a comprehensive statistical distribution diagnostic report
    for all numerical features in the supplied DataFrame.
    
    Returns
    -------
    pd.DataFrame: Clean, sorted audit DataFrame.
    \"\"\"
    num_cols = data_df.select_dtypes(include=[np.number]).columns.tolist()
    # Exclude binary target if present
    if "default_risk" in num_cols:
        num_cols.remove("default_risk")
        
    records = []
    for col in num_cols:
        s = data_df[col].dropna()
        n = len(s)
        mean_val = s.mean()
        std_val = s.std()
        median_val = s.median()
        min_val = s.min()
        max_val = s.max()
        p01, p05, p25, p75, p95, p99 = np.percentile(s, [1, 5, 25, 75, 95, 99])
        iqr = p75 - p25
        skew_val = s.skew()
        kurt_val = s.kurtosis() # Fisher's excess kurtosis (Normal = 0.0)
        
        has_zeros = (s == 0).any()
        has_negatives = (s < 0).any()
        pct_zero = (s == 0).mean() * 100
        
        # Diagnostic Assessment
        if abs(skew_val) < 0.5:
            shape_label = "Approx. Symmetric"
        elif skew_val >= 1.0:
            shape_label = "Heavy Right Skew"
        elif skew_val > 0.5:
            shape_label = "Moderate Right Skew"
        elif skew_val <= -1.0:
            shape_label = "Heavy Left Skew"
        else:
            shape_label = "Moderate Left Skew"
            
        records.append({
            "Feature": col,
            "Count": n,
            "Mean": mean_val,
            "Std Dev": std_val,
            "Min": min_val,
            "P05": p05,
            "Median (P50)": median_val,
            "P95": p95,
            "Max": max_val,
            "IQR": iqr,
            "Skewness": skew_val,
            "Kurtosis": kurt_val,
            "Zeros?": f"Yes ({pct_zero:.1f}%)" if has_zeros else "No",
            "Negatives?": "Yes" if has_negatives else "No",
            "Shape Diagnostic": shape_label
        })
        
    report = pd.DataFrame(records)
    # Sort by absolute skewness descending
    report["AbsSkew"] = report["Skewness"].abs()
    report = report.sort_values(by="AbsSkew", ascending=False).drop(columns=["AbsSkew"])
    return report.reset_index(drop=True)

# Execute distribution report on master dataset
dist_report = numerical_distribution_report(df)
print("=== COMPREHENSIVE NUMERICAL DISTRIBUTION DIAGNOSTIC REPORT ===")
display(dist_report.round(2))
"""))

    # Markdown: Section 5 Skewness & Kurtosis
    cells.append(('markdown', """---
## 5. Skewness: Theory, Formulas, and Practical Heuristics

### Mathematical Definition of Skewness
Skewness is the standardized third central moment of a probability distribution. It quantifies the degree and direction of asymmetry relative to the mean:

$$\\tilde{\\mu}_3 = \\mathbb{E}\\left[ \\left( \\frac{X - \\mu}{\\sigma} \\right)^3 \\right] = \\frac{\\mathbb{E}[(X - \\mu)^3]}{(\\mathbb{E}[(X - \\mu)^2])^{3/2}}$$

In sample statistics, Pandas and Scikit-Learn utilize the **adjusted Fisher-Pearson standardized moment coefficient** ($G_1$), which corrects for small-sample bias:

$$g_1 = \\frac{m_3}{m_2^{3/2}} = \\frac{\\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^3}{\\left[ \\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^2 \\right]^{3/2}}$$

$$G_1 = \\frac{\\sqrt{n(n-1)}}{n - 2} \\, g_1$$

### Interpretation of Skewness Values

```text
Skewness ≈ 0:   [ Symmetric / Gaussian-like ]      Mean ≈ Median ≈ Mode
Positive (> 0): [ Right Skew / Long Right Tail ]   Mean > Median > Mode
Negative (< 0): [ Left Skew / Long Left Tail ]     Mean < Median < Mode
```

### Heuristics vs Dogmatic Laws
In classical statistics literature (e.g., Bulmer, 1979), common rule-of-thumb thresholds are cited:
* $|\\text{Skewness}| < 0.5$: Approximately symmetric.
* $0.5 \\le |\\text{Skewness}| \\le 1.0$: Moderately skewed.
* $|\\text{Skewness}| > 1.0$: Highly skewed.

> **CRITICAL PROFESSIONAL INSIGHT**:
> **Never treat these thresholds as universal laws.** In production machine learning:
> 1. A feature with skewness of $0.95$ vs $1.05$ does not cross an arbitrary physical phase change.
> 2. What matters is the **sensitivity of the downstream model family**:
>    * Tree-based algorithms (Random Forest, LightGBM) split strictly on sorted quantiles; rank order is invariant to monotonic transformations, rendering skewness largely irrelevant to split choice.
>    * Ordinary Least Squares (OLS) Linear Regression, Ridge, and Lasso assume homoscedasticity and normality of residuals $\\epsilon \\sim \\mathcal{N}(0, \\sigma^2)$; extreme right-skewed predictors compress most observations into a dense clump while leverage points dominate the coefficient estimates.
"""))

    # Code: Section 5 Skewness Extraction & Verification
    cells.append(('code', """# Section 5: Skewness Extraction and Ranking
num_features = df.select_dtypes(include=[np.number]).drop(columns=["default_risk"])
skew_series = num_features.skew().sort_values(ascending=False)

print("--- NUMERICAL FEATURES RANKED BY SKEWNESS ---")
for feat, val in skew_series.items():
    direction = "Right Skew (+)" if val > 0 else "Left Skew (-)"
    severity = "Extreme" if abs(val) > 2.0 else ("High" if abs(val) > 1.0 else ("Moderate" if abs(val) > 0.5 else "Symmetric"))
    print(f"{feat:25s} : Skewness = {val:+7.3f} | {direction} | {severity}")
"""))

    # Markdown: Section 6 Distribution Visualization
    cells.append(('markdown', """---
## 6. Distribution Visualization: Histograms, KDE, Boxplots, and ECDFs

A numerical report must always be corroborated visually. Different visual representations illuminate different distributional pathologies:
* **Histogram + Kernel Density Estimate (KDE)**: Directly displays mode location, multimodality, and tail decay rate.
* **Boxplot**: Highlights median, Interquartile Range ($IQR$), and individual outlier points beyond $1.5 \\times IQR$.
* **Empirical Cumulative Distribution Function (ECDF)**: Avoids binning artifacts and clearly displays quantile acceleration:
$$F_n(x) = \\frac{1}{n} \\sum_{i=1}^n \\mathbb{I}(x_i \\le x)$$

Let us visually inspect four distinct distributions from our master dataset:
1. `annual_income`: Classical heavy right skew.
2. `debt`: Extreme heavy-tailed Pareto financial variable.
3. `credit_score`: Bell-shaped, approximately normal distribution.
4. `account_balance`: Bimodal/skewed with negative overdrafts.
"""))

    # Code: Section 6 Distribution Visualization
    cells.append(('code', """# Section 6: Comprehensive Distribution Visualization
selected_feats = ["annual_income", "debt", "credit_score", "account_balance"]
fig, axes = plt.subplots(4, 3, figsize=(18, 16))

for idx, col in enumerate(selected_feats):
    s = df[col]
    
    # 1. Histogram + KDE
    sns.histplot(s, kde=True, ax=axes[idx, 0], color="#1f77b4", bins=40)
    axes[idx, 0].set_title(f"{col}: Histogram + KDE (Skew: {s.skew():.2f})", fontweight="bold")
    axes[idx, 0].set_ylabel("Count")
    
    # 2. Boxplot
    sns.boxplot(x=s, ax=axes[idx, 1], color="#ff7f0e", fliersize=2)
    axes[idx, 1].set_title(f"{col}: Boxplot (Outlier Diagnosis)", fontweight="bold")
    axes[idx, 1].set_xlabel("Value")
    
    # 3. ECDF (Empirical Cumulative Distribution Function)
    sns.ecdfplot(s, ax=axes[idx, 2], color="#2ca02c", linewidth=2)
    axes[idx, 2].set_title(f"{col}: ECDF", fontweight="bold")
    axes[idx, 2].set_ylabel("Cumulative Probability")

plt.tight_layout()
plt.show()
"""))

    # Markdown: Section 7 Why Transform Features
    cells.append(('markdown', """---
## 7. Why Transform Features? The 7 Practical Reasons

Transforming raw numerical variables into modified representations is one of the most impactful feature engineering operations in machine learning. However, transforming features blindly without understanding the underlying statistical justification can cause unintended harm.

Here are the **7 practical reasons** to transform features:

### 1. Reduce Skewness
Skewed features bunch 90% of observations into a narrow band while the remaining 10% stretch out over orders of magnitude. Non-linear transformations spread out the dense clump and bring extreme tail values closer to the center.

### 2. Compress Extreme Values
In financial and clickstream domains, top percentiles can be $100\\times$ to $10,000\\times$ the median. Rather than deleting these observations as "outliers", mathematical transformations compress the dynamic range while preserving their relative ordering and information content.

### 3. Stabilize Variance (Homoscedasticity)
Many physical and economic processes exhibit variance proportional to the level: as income or transaction volume grows, the variability expands. Logarithmic and power transformations stabilize variance, satisfying the homoscedasticity assumption required by linear models.

### 4. Linearize Relationships
Real-world relationships are frequently multiplicative rather than additive:
$$Y = A \\cdot X_1^{\\beta_1} \\cdot X_2^{\\beta_2} \\implies \\ln(Y) = \\ln(A) + \\beta_1 \\ln(X_1) + \\beta_2 \\ln(X_2)$$
Applying a log transformation converts a non-linear power-law relationship into an additive linear relationship that linear regression and ridge can model perfectly.

### 5. Improve Numerical Optimization & Conditioning
In neural networks, logistic regression, and support vector machines, gradient descent updates parameter weights via:
$$\\theta \\leftarrow \\theta - \\alpha \\nabla_{\\theta} L$$
Heavily skewed input features produce ill-conditioned, elongated loss surfaces (high condition number of the Hessian), leading to oscillatory, slow, or diverging gradient updates. Symmetric, well-scaled distributions produce spherical loss contours and rapid convergence.

### 6. Assist Distance-Based Algorithms
In algorithms that calculate Euclidean distances (KNN, K-Means, DBSCAN), a long tail creates isolated sparse regions where distance metrics lose discriminative power.

### 7. Make Distributions Easier to Model
Many statistical methodologies (Gaussian Mixture Models, Linear Discriminant Analysis, Kalman filters) explicitly assume multivariate normality. Transformations bridge the gap between empirical raw distributions and parametric model assumptions.

---

### **When is Transformation Unnecessary?**
> **Tree-Based Models Are Split-Invariant**:
> Decision Trees (and ensembles like Random Forest, ExtraTrees, XGBoost, LightGBM, CatBoost) choose split thresholds based on sorted values:
> $$\\text{Split: } X_j \\le \\tau$$
> Any strictly monotonically increasing transformation $f(x)$ (such as $\\ln(x)$, $\\sqrt{x}$, or Box-Cox) simply maps threshold $\\tau$ to $f(\\tau)$. The partition of samples into left and right child nodes remains **identical**.
> Therefore, you do **not** need to transform features purely for tree-based algorithms, unless you are combining them with linear components or distance-based regularizers!
"""))

    return cells
