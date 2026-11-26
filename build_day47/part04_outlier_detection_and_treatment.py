"""
part04_outlier_detection_and_treatment.py
Sections 20 - 30:
- Section 20: Outliers — Foundations & Taxonomy (Outlier != Error, 4 Types)
- Section 21: Outlier Detection Framework (Detect -> Investigate -> Classify -> Decide -> Treat -> Validate)
- Section 22: IQR Method (Tukey's Fences, Reusable detect_iqr_outliers)
- Section 23: Visualizing IQR Outliers (Boxplots, Histograms, Shaded KDE tails)
- Section 24: Z-Score Method (z = (x-mu)/sigma, Heuristic |z|>3, Skewed Breakdown)
- Section 25: Robust Z-Score / MAD (Median Absolute Deviation, Resistance to Masking)
- Section 26: Percentile-Based Outlier Detection (Quantiles 1% / 99%)
- Section 27: Winsorization (Percentile Capping, Reusable Function, Visual Shift)
- Section 28: Clipping (df.clip(lower, upper), Safe Bounding)
- Section 29: Log Transformation (np.log1p, Compressing Tails, Skewness Correction)
- Section 30: Outliers and Model Types (Linear, KNN, SVM, PCA, Tree Models)
"""

def get_cells():
    cells = []

    # Section 20: Outliers — Foundations & Taxonomy
    cells.append(('markdown', """---

## 20. OUTLIERS: TAXONOMY, FOUNDATIONS & THE ERROR FALLACY

A foundational rule of data science is:

$$\\mathbf{Outlier \\neq Error}$$

> **Core Definition**: An outlier is an observation that lies an abnormal distance from other values in a random sample from a population.

```
                             THE 4 TYPES OF OUTLIERS
  
    ┌─────────────────────────────────────────────────────────────────┐
    │ 1. LEGITIMATE EXTREME VALUES (Keep / Preserve)                  │
    │ Valid real-world occurrences reflecting high-value activity.    │
    │ Example: A corporate CEO earning $2.5M salary; Amazon Prime Day │
    │ bulk ordering $50,000 of electronics.                           │
    │ -> DELETING DESTROYS BUSINESS REALITY & PROFIT MODELING!        │
    └────────────────────────────────┬────────────────────────────────┘
                                     │
                                     ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │ 2. DATA ENTRY & HUMAN BLUNDERS (Correct or Remove)              │
    │ Typos and keyboard slips during manual record entry.            │
    │ Example: Age entered as 250; Annual income entered as           │
    │ 9,999,999,999; Negative loan amounts (-$1,200).                 │
    │ -> MUST BE PURGED OR REPAIRED!                                  │
    └────────────────────────────────┬────────────────────────────────┘
                                     │
                                     ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │ 3. SENSOR & PIPELINE MALFUNCTIONS (Flag or Impute)              │
    │ Hardware glitch, dropped packet, buffer overflow, or null code. │
    │ Example: Engine temperature sensor transmitting -273°C; GPS pin │
    │ latitude 0.000, longitude 0.000 (Null Island).                  │
    │ -> SYSTEMATIC ARTIFACT REQUIRING DATA ENGINEERING INTERVENTION. │
    └────────────────────────────────┬────────────────────────────────┘
                                     │
                                     ▼
    ┌─────────────────────────────────────────────────────────────────┐
    │ 4. RARE GENUINE EVENTS / BLACK SWANS (Model Separately)         │
    │ Legitimate macro shocks or extreme anomalies.                   │
    │ Example: Global pandemic stock market crash; sophisticated      │
    │ zero-day credit card cyber-fraud spree.                         │
    │ -> CRITICAL SIGNALS FOR ANOMALY DETECTION / RISK ENSEMBLES!     │
    └─────────────────────────────────────────────────────────────────┘
```

Beginners often treat outlier detection as an automated "search and destroy" routine. **Blindly removing outliers wipes out your most valuable customers, obscures rare fraud signals, and produces models that fail under market stress.**
"""))

    cells.append(('code', """# Section 20: Concrete Demonstrations of the 4 Outlier Categories
sample_outlier_cases = pd.DataFrame({
    'Customer_ID': ['CUST-00042', 'CUST-01289', 'CUST-09412', 'CUST-38104'],
    'Feature': ['annual_income', 'age', 'loan_amount', 'monthly_spend'],
    'Observed_Value': ['$1,850,000.00', '250 years', '-$1,200.00', '$38,500.00'],
    'Classification': ['Legitimate Extreme', 'Data Entry Error', 'Domain Constraint Violation', 'Legitimate High-Value'],
    'Root_Cause': [
        'Chief Medical Officer client; valid wealth account',
        'Keyboard slip (likely meant 25 or 50)',
        'Sign inversion or accounting refund error',
        'Luxury corporate procurement cardholder'
    ],
    'Defensible_Action': [
        'RETAIN (Transform with log1p or RobustScaler)',
        'CORRECT (Impute with median or set to NaN)',
        'INVESTIGATE / REPAIR (Take absolute value or NaN)',
        'RETAIN (Winsorize only if linear model requires)'
    ]
})
display(sample_outlier_cases)
"""))

    # Section 21: Outlier Detection Framework
    cells.append(('markdown', """---

## 21. THE 6-STEP OUTLIER DECISION FRAMEWORK

To prevent destructive, unprincipled data manipulation, professional engineering teams follow a rigorous **6-Step Decision Cycle**:

```
                                  THE 6-STEP CYCLE
  
      ┌─────────────────────────────────────────────────────────────┐
      │ 1. DETECT: Apply statistical or ML anomaly algorithms       │
      │    (IQR Fences, Robust Z-scores, Isolation Forest).         │
      └──────────────────────────────┬──────────────────────────────┘
                                     │
                                     ▼
      ┌─────────────────────────────────────────────────────────────┐
      │ 2. INVESTIGATE: Inspect surrounding context & cross-column  │
      │    correlations (Is high spend supported by high income?).  │
      └──────────────────────────────┬──────────────────────────────┘
                                     │
                                     ▼
      ┌─────────────────────────────────────────────────────────────┐
      │ 3. CLASSIFY: Determine whether the point is a physical      │
      │    error, system malfunction, or valid extreme event.       │
      └──────────────────────────────┬──────────────────────────────┘
                                     │
                                     ▼
      ┌─────────────────────────────────────────────────────────────┐
      │ 4. DECIDE: Select the least destructive, defensible action  │
      │    (Keep, Correct, Flag, Clip/Winsorize, or Drop).          │
      └──────────────────────────────┬──────────────────────────────┘
                                     │
                                     ▼
      ┌─────────────────────────────────────────────────────────────┐
      │ 5. TREAT IF JUSTIFIED: Execute transformation only on       │
      │    the training partition to prevent leakage.               │
      └──────────────────────────────┬──────────────────────────────┘
                                     │
                                     ▼
      ┌─────────────────────────────────────────────────────────────┐
      │ 6. VALIDATE: Compare before/after distributions and audit   │
      │    impact on business metrics and downstream generalization.│
      └─────────────────────────────────────────────────────────────┘
```

> **Guiding Axiom**: *Detection is a mathematical exercise. Treatment is a business and risk decision.*
"""))

    # Section 22: IQR Method
    cells.append(('markdown', """---

## 22. IQR METHOD (TUKEY'S FENCES)

Introduced by statistician John Tukey in 1977, the **Interquartile Range (IQR)** method is a non-parametric outlier detection technique based on order statistics:

$$Q_1 = \\text{25th Percentile}$$
$$Q_3 = \\text{75th Percentile}$$
$$\\text{IQR} = Q_3 - Q_1$$

The bounds (Tukey's Fences) are defined as:
$$\\text{Lower Bound} = Q_1 - k \\times \\text{IQR}$$
$$\\text{Upper Bound} = Q_3 + k \\times \\text{IQR}$$

* **Standard Outliers**: $k = 1.5$ (Corresponds approximately to $\\pm 2.7\\sigma$ in a normal distribution, flagging $\\approx 0.7\\%$ of Gaussian data).
* **Extreme Outliers**: $k = 3.0$ (Corresponds approximately to $\\pm 4.7\\sigma$).

Let us construct a production-ready, reusable function: `detect_iqr_outliers(series, k=1.5)`.
"""))

    cells.append(('code', """# Section 22: Reusable IQR Outlier Detection Function
def detect_iqr_outliers(series: pd.Series, k: float = 1.5) -> dict:
    \"\"\"
    Detects univariate outliers using Tukey's Interquartile Range fences.
    
    Parameters:
        series: Pandas Series of numeric observations
        k: IQR multiplier (default 1.5 for standard, 3.0 for extreme)
        
    Returns:
        Dictionary containing lower bound, upper bound, outlier counts,
        percentages, and boolean outlier mask.
    \"\"\"
    clean_s = series.dropna()
    q1 = clean_s.quantile(0.25)
    q3 = clean_s.quantile(0.75)
    iqr = q3 - q1
    
    lower_bound = q1 - k * iqr
    upper_bound = q3 + k * iqr
    
    outlier_mask = (series < lower_bound) | (series > upper_bound)
    outlier_count = outlier_mask.sum()
    outlier_pct = (outlier_count / len(series)) * 100
    
    return {
        'q1': round(q1, 2),
        'q3': round(q3, 2),
        'iqr': round(iqr, 2),
        'lower_bound': round(lower_bound, 2),
        'upper_bound': round(upper_bound, 2),
        'outlier_count': int(outlier_count),
        'outlier_pct': round(outlier_pct, 2),
        'outlier_indices': series[outlier_mask].index.tolist(),
        'mask': outlier_mask
    }

# Run IQR on annual_income and monthly_spend
iqr_income = detect_iqr_outliers(df_master['annual_income'], k=1.5)
iqr_spend = detect_iqr_outliers(df_master['monthly_spend'], k=1.5)

print("=== IQR OUTLIER DETECTION RESULTS ===")
print(f"Annual Income:  Bounds = [${iqr_income['lower_bound']:,.2f}, ${iqr_income['upper_bound']:,.2f}] | Outliers = {iqr_income['outlier_count']:,} ({iqr_income['outlier_pct']}%)")
print(f"Monthly Spend:  Bounds = [${iqr_spend['lower_bound']:,.2f}, ${iqr_spend['upper_bound']:,.2f}] | Outliers = {iqr_spend['outlier_count']:,} ({iqr_spend['outlier_pct']}%)")
"""))

    # Section 23: Visualizing IQR Outliers
    cells.append(('markdown', """---

## 23. VISUALIZING IQR OUTLIERS: DUAL-PANEL DISTRIBUTION PROFILES

To understand why Tukey's fences flagged these observations, we generate dual-panel diagnostic visualizations combining **Boxplots, Histograms, and KDE Densities** with explicit boundary lines.
"""))

    cells.append(('code', """# Section 23: Visualizing IQR Fences on Skewed Distributions
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Panel 1: Annual Income Distribution with IQR Fences
ax1 = axes[0]
valid_inc = df_master['annual_income'].dropna()
sns.histplot(valid_inc, bins=60, kde=True, ax=ax1, color='#2980b9', edgecolor='black', alpha=0.6)
ax1.axvline(iqr_income['upper_bound'], color='#c0392b', linestyle='--', linewidth=2, label=f"Upper Fence: ${iqr_income['upper_bound']:,.0f}")
ax1.axvline(valid_inc.median(), color='#27ae60', linestyle='-', linewidth=2, label=f"Median: ${valid_inc.median():,.0f}")
ax1.set_xlim(0, 400000) # Zoom into practical range
ax1.set_title('Annual Income: Density & Tukey Fence ($1.5 \\times IQR$)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Annual Income ($)', fontsize=11)
ax1.legend(loc='upper right')

# Panel 2: Monthly Spend Boxplot with Outlier Tail
ax2 = axes[1]
sns.boxplot(x=df_master['monthly_spend'], ax=ax2, color='#e67e22', flierprops={'marker': 'o', 'markersize': 3, 'alpha': 0.3})
ax2.axvline(iqr_spend['upper_bound'], color='#c0392b', linestyle='--', linewidth=2, label=f"Upper Fence: ${iqr_spend['upper_bound']:,.0f}")
ax2.set_title('Monthly Spend: Boxplot Outlier Tail', fontsize=12, fontweight='bold')
ax2.set_xlabel('Monthly Spend ($)', fontsize=11)
ax2.legend(loc='upper right')

plt.tight_layout()
plt.show()
"""))

    # Section 24: Z-Score Method
    cells.append(('markdown', """---

## 24. CLASSICAL Z-SCORE METHOD & ITS MATHEMATICAL PITFALLS

The classical **Z-score** quantifies how many standard deviations an observation deviates from the sample mean:

$$Z = \\frac{x - \\mu}{\\sigma}$$

* Common Heuristic Threshold: Flag as outlier if $|Z| > 3.0$ (in a theoretical Gaussian distribution, $P(|Z| > 3.0) \\approx 0.27\\%$).

### **Why Z-Scores Fail Catastrophically on Real Enterprise Data:**
1. **The Gaussian Assumption**: The Z-score formula assumes the underlying data is normally distributed. On right-skewed variables (income, spend, transactions), Z-scores are severely distorted.
2. **Masking & Swamping Effect**: Both the sample mean $\\mu$ and sample standard deviation $\\sigma$ are **themselves extremely vulnerable to outliers**! A single massive blunder (e.g. `income = $999,999,999`) inflates $\\sigma$ so heavily that all other true outliers will have small Z-scores and remain completely undetected (Masking).
"""))

    cells.append(('code', """# Section 24: Computing Classical Z-Scores and Demonstrating Masking
from scipy import stats

def detect_zscore_outliers(series: pd.Series, threshold: float = 3.0) -> dict:
    clean_s = series.dropna()
    z_scores = np.abs(stats.zscore(clean_s))
    outlier_mask = z_scores > threshold
    return {
        'threshold': threshold,
        'outlier_count': int(outlier_mask.sum()),
        'outlier_pct': round((outlier_mask.sum() / len(clean_s)) * 100, 2),
        'max_z_score': round(z_scores.max(), 2)
    }

z_clean = detect_zscore_outliers(df_master['credit_score'])

# Inject a single extreme artifact into income to illustrate the Masking Effect
corrupted_income = df_master['annual_income'].dropna().copy()
corrupted_income.iloc[0] = 1000000000.0 # $1 Billion typo

z_normal_income = detect_zscore_outliers(df_master['annual_income'])
z_corrupted_income = detect_zscore_outliers(corrupted_income)

print("=== CLASSICAL Z-SCORE EVALUATION ===")
print("Credit Score (Normally Distributed):", z_clean)
print("Annual Income (Original Clean):       ", z_normal_income)
print("Annual Income (Single $1B Typo):      ", z_corrupted_income, " <-- MASKING: Outlier count plummeted!")
"""))

    # Section 25: Robust Z-Score (MAD)
    cells.append(('markdown', """---

## 25. ROBUST Z-SCORE USING MEDIAN ABSOLUTE DEVIATION (MAD)

To eliminate the masking and swamping vulnerabilities of the classical Z-score, statisticians use **Robust Standardization** based on the **Median** and **Median Absolute Deviation (MAD)**:

$$\\text{MAD} = \\text{Median}(|x_i - \\text{Median}(X)|)$$
$$\\text{Modified } Z_i = \\frac{0.6745 \\times (x_i - \\text{Median}(X))}{\\text{MAD}}$$

* The scaling factor $0.6745$ makes the Modified Z-score asymptotically equivalent to the standard Z-score for a Gaussian distribution, because $\\text{MAD} \\approx 0.6745 \\times \\sigma$ when $X \\sim \\mathcal{N}(\\mu, \\sigma^2)$.
* **Breakdown Point of 50%**: Up to $50\\%$ of the observations in the dataset can be completely corrupted before the median and MAD break down!
"""))

    cells.append(('code', """# Section 25: Reusable Robust Z-Score / MAD Implementation
def detect_robust_zscore_outliers(series: pd.Series, threshold: float = 3.5) -> dict:
    \"\"\"
    Detects outliers using Median and Median Absolute Deviation (MAD).
    \"\"\"
    clean_s = series.dropna()
    med = clean_s.median()
    mad = np.median(np.abs(clean_s - med))
    
    # Protect against divide-by-zero on low-entropy features
    if mad == 0:
        mad = np.mean(np.abs(clean_s - med))
        
    modified_z = 0.6745 * (clean_s - med) / mad
    outlier_mask = np.abs(modified_z) > threshold
    
    return {
        'median': round(med, 2),
        'mad': round(mad, 2),
        'threshold': threshold,
        'outlier_count': int(outlier_mask.sum()),
        'outlier_pct': round((outlier_mask.sum() / len(clean_s)) * 100, 2),
        'modified_z': modified_z
    }

mad_income = detect_robust_zscore_outliers(df_master['annual_income'], threshold=3.5)
print("=== ROBUST Z-SCORE (MAD) OUTLIER AUDIT ===")
print(f"Median Annual Income: ${mad_income['median']:,.2f} | MAD: ${mad_income['mad']:,.2f}")
print(f"Outliers Flagged:     {mad_income['outlier_count']:,} ({mad_income['outlier_pct']}%)")
"""))

    # Section 26: Percentile-Based Outlier Detection
    cells.append(('markdown', """---

## 26. PERCENTILE-BASED DETECTION & TRUNCATION

In high-volume risk analytics and automated feature stores, fixed statistical distributions are often replaced by empirical quantile cutoffs:
* **Lower Threshold**: $P_{0.01}$ (1st Percentile) or $P_{0.005}$ (0.5th Percentile)
* **Upper Threshold**: $P_{0.99}$ (99th Percentile) or $P_{0.995}$ (99.5th Percentile)

Observations outside these bounds are isolated for inspection or bounding.
"""))

    cells.append(('code', """# Section 26: Percentile Boundaries Audit
p01 = df_master['monthly_spend'].quantile(0.01)
p99 = df_master['monthly_spend'].quantile(0.99)
pct_outliers = (df_master['monthly_spend'] < p01) | (df_master['monthly_spend'] > p99)

print("=== PERCENTILE THRESHOLDS FOR MONTHLY SPEND ===")
print(f"1st Percentile (Lower):  ${p01:.2f}")
print(f"99th Percentile (Upper): ${p99:.2f}")
print(f"Total Points Outside 1st/99th Percentiles: {pct_outliers.sum():,} ({pct_outliers.mean()*100:.2f}%)")
"""))

    # Section 27: Winsorization
    cells.append(('markdown', """---

## 27. WINSORIZATION: PRESERVING SAMPLE SIZE VIA PERCENTILE CAPPING

Named after biostatistician Charles Winsor, **Winsorization** does not discard extreme observations; instead, it caps them at designated percentile fences:

$$x_{winsorized} = \\begin{cases} P_{lower} & \\text{if } x < P_{lower} \\\\ x & \\text{if } P_{lower} \\leq x \\leq P_{upper} \\\\ P_{upper} & \\text{if } x > P_{upper} \\end{cases}$$

### **Advantages of Winsorization:**
* **Sample Size Preservation**: Zero rows are dropped ($N$ remains 100% constant).
* **Mitigates Leveraged Points**: Eliminates extreme gradient leverage in linear models without creating missing values.
* **Non-destructive**: Preserves relative ranking of extreme instances at the ceiling/floor.
"""))

    cells.append(('code', """# Section 27: Reusable Winsorization Function with Distribution Comparison
def winsorize_series(series: pd.Series, lower_pct: float = 0.01, upper_pct: float = 0.01) -> pd.Series:
    \"\"\"
    Winsorizes a pandas Series by capping values at empirical percentiles.
    \"\"\"
    s = series.copy()
    lower_val = s.quantile(lower_pct)
    upper_val = s.quantile(1.0 - upper_pct)
    return s.clip(lower=lower_val, upper=upper_val)

# Winsorize monthly spend at 1% and 99%
spend_raw = df_master['monthly_spend'].dropna()
spend_winsorized = winsorize_series(spend_raw, lower_pct=0.01, upper_pct=0.01)

print("=== WINSORIZATION DISTRIBUTION IMPACT ===")
print(f"Raw Max Spend:        ${spend_raw.max():,.2f}")
print(f"Winsorized Max Spend: ${spend_winsorized.max():,.2f}")
print(f"Raw Std Dev:          ${spend_raw.std():,.2f}")
print(f"Winsorized Std Dev:   ${spend_winsorized.std():,.2f} (Controlled tail variance)")
"""))

    # Section 28: Clipping
    cells.append(('markdown', """---

## 28. HARD THRESHOLD CLIPPING

While Winsorization sets dynamic bounds based on empirical sample quantiles, **Clipping** sets **deterministic, domain-grounded physical boundaries**:

```python
series.clip(lower=min_allowable, upper=max_allowable)
```

* **When to Clip**: When features have physical, contractual, or regulatory limits (e.g. `credit_score.clip(300, 850)`, `customer_satisfaction.clip(1.0, 5.0)`, `loan_amount.clip(lower=0.0)`).
* **Why Clipping is Superior to Dropping**: Dropping a customer because their recorded credit score is 852 (due to a vendor rounding bug) discards valid business revenue. Clipping to 850 repairs the domain violation instantly.
"""))

    cells.append(('code', """# Section 28: Domain-Grounded Physical Clipping
raw_credit_invalid = (df_master['credit_score'] < 300) | (df_master['credit_score'] > 850)
print(f"Invalid Credit Score Records Before Clipping: {raw_credit_invalid.sum()}")

clipped_credit = df_master['credit_score'].clip(lower=300.0, upper=850.0)
post_credit_invalid = (clipped_credit < 300) | (clipped_credit > 850)
print(f"Invalid Credit Score Records After Clipping:  {post_credit_invalid.sum()} (Cleanly Bounded!)")
"""))

    # Section 29: Log Transformation
    cells.append(('markdown', """---

## 29. LOGARITHMIC TRANSFORMATION: SKEWNESS REDUCTION

For heavily right-skewed variables (e.g. income, wealth, asset value, daily transaction volumes), outliers are often not errors at all; they are the natural consequence of a **Log-normal or Pareto power-law distribution**.

Applying a log transformation:
$$y = \\log_e(x + 1) = \\text{np.log1p}(x)$$

* Compresses the exponential right tail into a symmetric Gaussian-like distribution.
* Converts multiplicative variance into additive variance.
* Dramatically stabilizes linear and distance-based estimators.
"""))

    cells.append(('code', """# Section 29: Skewness Correction via log1p Transformation
from scipy.stats import skew

valid_inc_series = df_master['annual_income'].dropna()
log_income = np.log1p(valid_inc_series)

skew_raw = skew(valid_inc_series)
skew_log = skew(log_income)

print("=== LOGARITHMIC SKEWNESS REDUCTION ===")
print(f"Raw Income Skewness:        {skew_raw:.3f} (Severely Right-Skewed)")
print(f"Log-Transformed Skewness:   {skew_log:.3f} (Approximately Symmetric / Gaussian!)")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(valid_inc_series, bins=50, ax=ax1, color='#2c3e50', kde=True)
ax1.set_title(f'Raw Income (Skew = {skew_raw:.2f})', fontweight='bold')
ax1.set_xlim(0, 400000)

sns.histplot(log_income, bins=50, ax=ax2, color='#16a085', kde=True)
ax2.set_title(f'Log1p Transformed Income (Skew = {skew_log:.2f})', fontweight='bold')
plt.tight_layout()
plt.show()
"""))

    # Section 30: Outliers and Machine Learning Models
    cells.append(('markdown', """---

## 30. OUTLIERS AND MACHINE LEARNING ALGORITHMS: SENSITIVITY MATRIX

How do different machine learning architectures respond to outliers?

| Model Family | Sensitivity | Failure Mechanism | Recommended Outlier Strategy |
|---|---|---|---|
| **Ordinary Least Squares (OLS)** | **Extreme** | Minimizes $\\sum (y - \\hat{y})^2$; extreme points exert massive leverage, rotating the hyper-plane. | Robust Regression (Huber/RANSAC), Log Transformation, Winsorization. |
| **K-Nearest Neighbors (KNN)** | **High** | Outliers distort Euclidean distances, contaminating neighbor queries and neighbor weights. | RobustScaler, QuantileTransformer, Anomaly filtering. |
| **Support Vector Machines (SVM)** | **Moderate / High** | Slack variable penalty ($C$) can be dominated by extreme outliers; boundary shifts. | Tune $C$ penalty carefully; use RobustScaler. |
| **Principal Component Analysis (PCA)** | **Extreme** | Maximize variance $\\sum (x_i - \\bar{x})^2$; the first principal component aligns directly toward outliers! | Robust PCA, PowerTransformer. |
| **Decision Trees & Random Forests** | **Low (Monotonic)** | Splits depend on rank order ($x \\leq \\theta$), not absolute Euclidean distance. | Retain valid extremes; check for domain errors. |
| **Gradient Boosting (GBDT)** | **Moderate** | Squaring losses ($L_2$) causes boosting to overfit single extreme residuals. | Use Huber loss or absolute error loss ($L_1$). |

> [!WARNING]
> **Debunking the Myth: "Tree Models Never Care About Outliers"**
> While decision tree split criteria are monotonic and immune to feature scaling, **data quality errors still corrupt tree models!**
> If an impossible age (`250`) or sentinel value (`-999`) is included, a tree will create dedicated leaf nodes isolating these bogus numbers, overfitting noise and misclassifying real customers at inference time!
"""))

    return cells
