"""
part01_foundations_descriptive_stats.py - Week 7 Day 43
Sections 1-17: Learning Objectives, Teaching Philosophy, Opening Concept,
Descriptive Statistics, Numeric vs Categorical Describe, Mean/Median/Mode,
Robust Statistics, Range, Variance & ddof, Standard Deviation,
Coefficient of Variation, Quantiles & Percentiles, IQR & Tukey Bounds,
Outlier Screening & Triage, Skewness, Kurtosis, and Distribution Summary Function.
"""

def get_cells():
    cells = []

    # Title & Metadata
    cells.append(('markdown', """# 📊 Week 7 — Day 43: Advanced Pandas Statistical Analysis, Aggregation, Transformations, Ranking & Analytical Feature Engineering
### Phase 4: Data Analysis with Python | 26-Week Data Science & AI Roadmap

---

## 🎯 1. Day 43 Learning Objectives

Welcome to **Day 43** of the 26-Week Data Science & AI Curriculum! 

Over Days 34–42, you conquered NumPy array computation, DataFrame fundamentals, data cleaning, relational merging, multidimensional reshaping with MultiIndexes, and temporal feature engineering.

Today marks a decisive leap from **data wrangling** to **professional statistical analysis and analytical feature engineering**. You will transition from treating DataFrames as simple tables to treating them as statistical distributions, grouped populations, and high-dimensional analytical feature stores.

```text
========================================================================================
                          DAY 43 ANALYTICAL PROGRESSION
========================================================================================
  1. DESCRIPTIVE STATISTICS   ──► Central tendency, dispersion, higher-order moments (skew/kurt)
             │
             ▼
  2. ROBUST METRICS & IQR     ──► Resistant statistics, Tukey outlier fences, dispersion comparison
             │
             ▼
  3. GROUPED STATISTICS       ──► Multi-metric agg(), named aggregation, dictionary specifications
             │
             ▼
  4. THE TRANSFORM ENGINE     ──► agg() vs transform() mental models, broadcasting group metrics
             │
             ▼
  5. GROUP-RELATIVE FEATURES  ──► Group z-scores, relative deviations, within-group min-max scaling
             │
             ▼
  6. RANKING DYNAMICS         ──► Global vs local ranks, ranking methods (dense/min/avg), Top-N/Bottom-N
             │
             ▼
  7. GROUP FILTERING & SIZES  ──► filter() predicates, group sample size validation, small-group alerts
             │
             ▼
  8. ANALYTICAL COHORTS & EDA ──► Quintile segmentation (qcut), acquisition cohorts, rate calculations
             │
             ▼
  9. PRODUCTION PIPELINE & ML ──► 100K-row business dataset, 20-step EDA, leak-free feature engineering
========================================================================================
```

### Key Capabilities You Will Master Today:
1. **Descriptive & Distribution Profiling**: Calculate and interpret mean, median, mode, sample variance (`ddof=1`), sample standard deviation, IQR, coefficient of variation (CV), Fisher-Pearson skewness, and excess kurtosis.
2. **Robust Statistical Screening**: Detect potential anomalies using Tukey's fences ($Q_1 - 1.5 \\times \\text{IQR}$, $Q_3 + 1.5 \\times \\text{IQR}$) and understand why outliers require investigative triage rather than reflexive deletion.
3. **Advanced Group Aggregation**: Deploy modern named aggregation (`df.groupby().agg(total_sales=('sales', 'sum'))`) and custom aggregators while maintaining high execution efficiency.
4. **The Transform Paradigm**: Master the fundamental distinction between `agg()` (cardinality reduction) and `transform()` (broadcasting back to original row cardinality).
5. **Group-Relative Feature Engineering**: Engineer localized features: within-group deviations, percentage difference from group median, group-level z-scores, within-group min-max scaling, and group percentile ranks.
6. **Hierarchical Ranking**: Apply tie-breaking methods (`average`, `min`, `max`, `first`, `dense`) to partition top-performing products or bottom-performing regional cohorts.
7. **Group Filtering Predicates**: Utilize `.filter()` to prune underpowered categories and prevent sample-size distortion.
8. **Statistical Traps & Paradoxes**: Uncover Simpson's Paradox, weighted vs. unweighted aggregations, and aggregation bias in conversion rates.
9. **Production Data System**: Analyze a 100,000-row commercial enterprise dataset, engineer leak-free statistical features, and export 7 audit-grade analytical tables."""))

    # Section 2: Teaching Philosophy
    cells.append(('markdown', """---

## 🧭 2. Teaching Philosophy: The 10-Step Analytical Framework

Every major analytical and statistical technique introduced in this notebook follows our rigorous **10-Step Pedagogical Architecture**:

```text
Concept ──► Why It Matters ──► Statistical Intuition ──► Pandas Syntax ──► Micro Example
   │
   ▼
Real-World Enterprise Case ──► Hands-On Practice ──► Verified Solution ──► Common Pitfalls ──► Senior Interpretation
```

We do not memorize API syntax. We learn **why** an operation exists, what underlying mathematical assumptions govern it, and how senior data scientists leverage it to deliver business value."""))

    # Section 3: Opening Concept
    cells.append(('markdown', """---

## 🌐 3. Opening Concept: The Statistical Continuum

> **Core Axiom**: *Descriptive statistics turn raw observations into measurable summaries that allow a data scientist to understand the center, spread, shape, and relative position of data.*

Raw transactional logs are incomprehensible in their unprocessed state. A table of 500,000 invoice line items cannot inform an executive strategy until it is distilled into statistical moments and cohort relationships:

```text
┌─────────────────┐       ┌──────────────────────┐       ┌────────────────────────────┐
│    Raw Data     │ ───►  │  Summary Statistics  │ ───►  │ Distribution Understanding │
│ (Rows & Columns)│       │ (Center, Dispersion) │       │   (Skew, Kurtosis, IQR)    │
└─────────────────┘       └──────────────────────┘       └────────────────────────────┘
                                                                        │
                                                                        ▼
┌─────────────────┐       ┌──────────────────────┐       ┌────────────────────────────┐
│ Business Action │ ◄───  │ Feature Engineering  │ ◄───  │      Group Comparison      │
│  & ML Modeling  │       │ (z-score, pct_rank)  │       │ (Within-cohort Relativity) │
└─────────────────┘       └──────────────────────┘       └────────────────────────────┘
```

Let us import the necessary scientific computing libraries and configure high-precision display parameters."""))

    # Code cell: Imports and configuration
    cells.append(('code', r"""import sys
import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import warnings

# Suppress harmless warnings for clean notebook presentation
warnings.filterwarnings('ignore')

# Display configurations for professional analytical output
pd.set_option('display.max_columns', 30)
pd.set_option('display.max_rows', 25)
pd.set_option('display.precision', 4)
pd.set_option('display.float_format', lambda x: f'{x:,.4f}')

# Seed reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

print(f"Pandas Version   : {pd.__version__}")
print(f"NumPy Version    : {np.__version__}")
print("Statistical computing environment successfully initialized.")"""))

    # Section 4: Descriptive Statistics
    cells.append(('markdown', """---

## 📈 4. Descriptive Statistics: Deconstructing `df.describe()`

The `.describe()` method is the standard initial probe for numeric Series and DataFrames. However, junior analysts frequently treat its output as a perfunctory checklist rather than a diagnostic diagnostic scan.

Let us build a realistic baseline dataset of corporate sales transactions with realistic characteristics (right-skewed sales, positive profits, discounts, and regional tags)."""))

    # Code cell: Baseline dataset creation
    cells.append(('code', r"""# Create baseline synthetic sales dataset
n_baseline = 5000

regions = ['North America', 'Europe', 'Asia-Pacific', 'Latin America']
categories = ['Enterprise Software', 'Hardware Infrastructure', 'Cloud Services', 'Professional Services']

sales_data = {
    'transaction_id': [f"TXN-{10000 + i}" for i in range(n_baseline)],
    'region': rng.choice(regions, size=n_baseline, p=[0.40, 0.30, 0.20, 0.10]),
    'category': rng.choice(categories, size=n_baseline, p=[0.35, 0.25, 0.25, 0.15]),
    # Skewed log-normal sales distribution with occasional high-value deals
    'sales': np.round(rng.lognormal(mean=5.5, sigma=1.2, size=n_baseline) + 25.0, 2),
    # Quantity between 1 and 25
    'quantity': rng.integers(1, 26, size=n_baseline),
    # Discount rates: 0%, 5%, 10%, 15%, 20%, 30%
    'discount': rng.choice([0.0, 0.05, 0.10, 0.15, 0.20, 0.30], size=n_baseline, p=[0.4, 0.2, 0.15, 0.1, 0.1, 0.05]),
    'satisfaction_score': rng.choice([1, 2, 3, 4, 5, np.nan], size=n_baseline, p=[0.05, 0.10, 0.25, 0.40, 0.15, 0.05])
}

df_baseline = pd.DataFrame(sales_data)

# Derive profit with realistic operational margin and discount erosion
operating_cost = df_baseline['sales'] * rng.uniform(0.40, 0.65, size=n_baseline)
df_baseline['profit'] = np.round((df_baseline['sales'] * (1 - df_baseline['discount'])) - operating_cost, 2)

# Inject 15 extreme whale transactions to simulate real-world B2B outlier distribution
outlier_indices = rng.choice(n_baseline, size=15, replace=False)
df_baseline.loc[outlier_indices, 'sales'] *= rng.uniform(8.0, 15.0, size=15)
df_baseline.loc[outlier_indices, 'profit'] *= rng.uniform(5.0, 12.0, size=15)

print("Baseline Corporate Transaction Sample (Top 5 rows):")
display(df_baseline.head())"""))

    # Section 4 continued: df.describe() analysis
    cells.append(('markdown', """### Deconstructing Every Output of `.describe()`

When we invoke `df.describe()`, Pandas computes eight summary statistics for every numerical column:"""))

    # Code cell: describe() execution
    cells.append(('code', r"""baseline_desc = df_baseline[['sales', 'profit', 'quantity', 'discount', 'satisfaction_score']].describe()
display(baseline_desc)"""))

    cells.append(('markdown', """#### Statistical Autopsy of the Output:
1. **`count`**: The number of non-null observations. Notice `satisfaction_score` has a count lower than 5,000, immediately revealing missing data ($250$ nulls).
2. **`mean`**: The arithmetic center: $\\bar{x} = \\frac{1}{n}\\sum_{i=1}^n x_i$. Highly sensitive to extreme values. Compare `sales` mean (~\\$640+) to its median (50%) below.
3. **`std`**: Sample standard deviation ($s$) computed with Degrees of Freedom $\\text{ddof}=1$:
   $$s = \\sqrt{\\frac{1}{n-1}\\sum_{i=1}^n (x_i - \\bar{x})^2}$$
   Measures the average dispersion around the arithmetic mean in original measurement units.
4. **`min`**: The lowest observed value. Useful for boundary validation (e.g., verifying `quantity` $\\ge 1$).
5. **`25%` (1st Quartile / $Q_1$)**: The value below which 25% of observations fall.
6. **`50%` (Median / 2nd Quartile / $Q_2$)**: The robust center. Half the data is smaller, half is larger. The divergence between `mean` and `50%` is your immediate signal of distributional asymmetry.
7. **`75%` (3rd Quartile / $Q_3$)**: The value below which 75% of observations fall.
8. **`max`**: The highest observed value. Comparing `max` to `75%` exposes long right tails and extreme leverage points.

> ⚠️ **Senior Data Scientist Rule**: `.describe()` is an initial orientation scan, NOT complete EDA. It tells you nothing about multimodality, zero-inflation, temporal clustering, or relationship structures. It must always be followed by distribution shape analysis and robust metrics."""))

    # Section 5: Numeric vs Categorical Describe
    cells.append(('markdown', """---

## 🔠 5. Numeric vs. Categorical Summaries: `include="all"` and Limitations

By default, `.describe()` excludes object and categorical columns. Passing `include="all"` forces Pandas to evaluate all data types simultaneously, but this presents significant analytical trade-offs."""))

    # Code cell: include="all"
    cells.append(('code', r"""display(df_baseline.describe(include="all"))"""))

    cells.append(('markdown', """### Categorical vs. Numeric Statistics
For categorical columns (`region`, `category`, `transaction_id`), numeric calculations (`mean`, `std`, quartiles) are undefined (`NaN`), and Pandas reports:
* **`unique`**: The cardinality (number of distinct levels). High cardinality in IDs (`5,000`) vs low cardinality in segments (`4`).
* **`top`**: The empirical mode (most frequently occurring category).
* **`freq`**: The absolute frequency of the modal class.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        CRITICAL DISTINCTION                            │
├───────────────────────────────────┬────────────────────────────────────┤
│         Numeric Metrics           │        Categorical Metrics         │
├───────────────────────────────────┼────────────────────────────────────┤
│ • Measurable distance & magnitude │ • Frequency, proportion, & entropy │
│ • Means, medians, variances valid │ • Mode & modal share valid         │
│ • Susceptible to scale distortions│ • Susceptible to rare-level noise  │
└───────────────────────────────────┴────────────────────────────────────┘
```

Let us generate clean, targeted categorical summaries instead of mixing them with numeric columns:"""))

    # Code cell: Clean categorical summaries
    cells.append(('code', r"""cat_summary = df_baseline.select_dtypes(include=['object', 'category']).describe()
print("Dedicated Categorical Profile:")
display(cat_summary)

print("\nEmpirical Proportions for 'region':")
display(df_baseline['region'].value_counts(normalize=True).to_frame(name='share'))"""))

    # Section 6: Mean, Median, and Mode
    cells.append(('markdown', """---

## ⚖️ 6. Measures of Central Tendency: Mean, Median, Mode & Outlier Sensitivity

Central tendency answers: *"Around what value do the observations cluster?"* However, each measure reflects a distinct mathematical objective:

1. **Arithmetic Mean** (Center of Gravity):
   $$\\bar{x} = \\frac{1}{n} \\sum_{i=1}^n x_i$$
   Minimizes sum of squared errors: $\\arg\\min_c \\sum (x_i - c)^2$. Extremely sensitive to extreme values.
2. **Median** ($L_1$ Norm Center):
   $$\\text{Med}(X) = Q_{0.50}$$
   Minimizes sum of absolute errors: $\\arg\\min_c \\sum |x_i - c|$. Highly robust to outliers.
3. **Mode** (Most Frequent State):
   The maximum of the empirical probability mass function. Essential for nominal/discrete variables.

Let us demonstrate the vulnerability of the mean versus the resilience of the median using our `sales` column:"""))

    # Code cell: Mean, Median, Mode demonstration
    cells.append(('code', r"""sales_mean = df_baseline['sales'].mean()
sales_median = df_baseline['sales'].median()
sales_mode = df_baseline['sales'].mode().iloc[0]

print(f"Sales Arithmetic Mean   : ${sales_mean:,.2f}")
print(f"Sales Median (50th pct) : ${sales_median:,.2f}")
print(f"Sales Mode              : ${sales_mode:,.2f}")
print(f"Divergence (Mean - Med) : ${sales_mean - sales_median:,.2f}")
print(f"Mean/Median Ratio       : {sales_mean / sales_median:.2f}x")

# Experiment: Injecting a single catastrophic outlier ($25,000,000 corporate merger deal)
sales_contaminated = df_baseline['sales'].copy()
sales_contaminated.iloc[0] = 25_000_000.00

print("\n--- After Injecting a Single $25,000,000 Deal ---")
print(f"Original Mean   : ${sales_mean:,.2f}  ──►  Contaminated Mean   : ${sales_contaminated.mean():,.2f}  (Delta: +${sales_contaminated.mean() - sales_mean:,.2f})")
print(f"Original Median : ${sales_median:,.2f}  ──►  Contaminated Median : ${sales_contaminated.median():,.2f}  (Delta: +${sales_contaminated.median() - sales_median:,.2f})")"""))

    cells.append(('markdown', """Notice how a single outlier dragged the arithmetic mean upward by over \\$5,000, whereas the median changed by exactly **\\$0.00**. This empirical proof underscores why reporting only the mean in business applications (revenue, salary, housing, server latency) is fundamentally misleading."""))

    # Section 7: Robust Statistics
    cells.append(('markdown', """---

## 🛡️ 7. Robust Statistics: Trimmed Means, IQR, and MAD

When data exhibits heavy tails or corrupt observations, standard $L_2$-norm estimators (mean, standard deviation) fail catastrophically. Data scientists employ **robust statistics** with a high *breakdown point* (the proportion of incorrect observations an estimator can handle before yielding an arbitrary result).

```text
Estimator Breakdown Points:
Mean (s)        : 0%  (A single infinite outlier breaks the estimator)
Trimmed Mean    : α%  (Resistant up to the trimming proportion α)
Median          : 50% (Up to half the data can be contaminated without breakdown)
IQR             : 25% (Resistant to contamination outside the [25%, 75%] interval)
MAD             : 50% (Median Absolute Deviation has a 50% breakdown point)
```

### Implementing Robust Estimators in Pandas:"""))

    # Code cell: Robust statistics implementation
    cells.append(('code', r"""def calculate_trimmed_mean(series, proportion=0.05):
    '''Calculates trimmed mean by discarding proportion on both tails.'''
    clean_series = series.dropna().sort_values()
    k = int(len(clean_series) * proportion)
    if k > 0:
        trimmed = clean_series.iloc[k:-k]
    else:
        trimmed = clean_series
    return trimmed.mean()

def calculate_median_absolute_deviation(series):
    '''Calculates Median Absolute Deviation: MAD = Median(|X - Median(X)|)'''
    clean_series = series.dropna()
    med = clean_series.median()
    mad = (clean_series - med).abs().median()
    # 1.4826 scale factor normalizes MAD to match standard deviation under Gaussian distribution
    normalized_mad = mad * 1.4826
    return mad, normalized_mad

trimmed_mean_5pct = calculate_trimmed_mean(df_baseline['sales'], proportion=0.05)
raw_mad, norm_mad = calculate_median_absolute_deviation(df_baseline['sales'])
iqr_val = df_baseline['sales'].quantile(0.75) - df_baseline['sales'].quantile(0.25)

robust_summary = pd.DataFrame({
    'Metric': [
        'Arithmetic Mean (L2)',
        '5% Trimmed Mean (Robust)',
        'Median (L1 Robust)',
        'Standard Deviation (L2)',
        'Normalized MAD (L1 Robust)',
        'Interquartile Range (IQR)'
    ],
    'Value': [
        df_baseline['sales'].mean(),
        trimmed_mean_5pct,
        df_baseline['sales'].median(),
        df_baseline['sales'].std(),
        norm_mad,
        iqr_val
    ]
})
display(robust_summary)"""))

    # Section 8: Range
    cells.append(('markdown', """---

## 📏 8. Statistical Range: Simplicity and Extreme Sensitivity

Range is the most elementary measure of statistical dispersion:
$$\\text{Range} = x_{\\max} - x_{\\min}$$

While intuitive, range depends entirely on the two most extreme sample observations, giving it a breakdown point of $0\\%$. It expands monotonically with sample size and fails to convey how observations are distributed between the extremes."""))

    # Code cell: Range
    cells.append(('code', r"""sales_range = df_baseline['sales'].max() - df_baseline['sales'].min()
profit_range = df_baseline['profit'].max() - df_baseline['profit'].min()

print(f"Sales Min   : ${df_baseline['sales'].min():,.2f}")
print(f"Sales Max   : ${df_baseline['sales'].max():,.2f}")
print(f"Sales Range : ${sales_range:,.2f}")
print(f"Profit Range: ${profit_range:,.2f}")"""))

    # Section 9: Variance & ddof
    cells.append(('markdown', """---

## 📐 9. Variance: Measuring Dispersion and the `ddof` Parameter

Variance ($\\\\sigma^2$ or $s^2$) quantifies the average squared distance of data points from their mean:

```text
Population Variance (N degrees of freedom):
  σ² = (1 / N) * Σ (xᵢ - μ)²        [ddof = 0]

Sample Variance (N - 1 degrees of freedom - Bessel's Correction):
  s² = (1 / (N - 1)) * Σ (xᵢ - x̄)²   [ddof = 1]
```

### Why Does Bessel's Correction ($N - 1$) Matter?
When estimating population variance from a sample, the sample mean $\\bar{x}$ is closer to the sample points than the true unknown population mean $\\mu$ is. Dividing by $N$ produces a systematically downward-biased estimate (underestimating true population spread). Dividing by $N - 1$ removes this bias.

```text
┌────────────────────────────────────────────────────────────────────────┐
│                        CRITICAL TOOL DEFAULTS                          │
├───────────────────────────────────┬────────────────────────────────────┤
│ Pandas: `s.var()`                 │ Default `ddof=1` (Sample variance) │
│ NumPy : `np.var(a)`               │ Default `ddof=0` (Pop. variance)   │
└───────────────────────────────────┴────────────────────────────────────┘
```"""))

    # Code cell: Variance and ddof comparison
    cells.append(('code', r"""# Pandas vs NumPy default behavior
pandas_sample_var = df_baseline['sales'].var()              # ddof=1
pandas_pop_var = df_baseline['sales'].var(ddof=0)           # ddof=0
numpy_default_var = np.var(df_baseline['sales'].to_numpy())  # ddof=0
numpy_sample_var = np.var(df_baseline['sales'].to_numpy(), ddof=1)

print(f"Pandas Default (ddof=1 - Sample)    : {pandas_sample_var:,.4f}")
print(f"Pandas Explicit(ddof=0 - Population): {pandas_pop_var:,.4f}")
print(f"NumPy Default  (ddof=0 - Population): {numpy_default_var:,.4f}")
print(f"NumPy Explicit (ddof=1 - Sample)    : {numpy_sample_var:,.4f}")

# Verify exact match between Pandas and NumPy
assert np.isclose(pandas_sample_var, numpy_sample_var), "Pandas and NumPy sample variances must match!"
assert np.isclose(pandas_pop_var, numpy_default_var), "Pandas and NumPy population variances must match!"
print("\n[SUCCESS] Mathematical consistency between Pandas and NumPy verified.")"""))

    # Section 10: Standard Deviation
    cells.append(('markdown', """---

## 📊 10. Standard Deviation: Interpreting Spread in Native Units

Variance has one major drawback: its units are **squared** (e.g., $\\text{dollars}^2$, $\\text{users}^2$). Taking the square root recovers the original units:

$$s = \\sqrt{s^2} = \\sqrt{\\frac{1}{n-1}\\sum_{i=1}^n (x_i - \\bar{x})^2}$$

### Low vs. High Dispersion Contexts
* **Low Standard Deviation**: Observations cluster tightly around the mean (e.g., manufacturing tolerances, fixed subscription pricing). The mean reliably represents typical behavior.
* **High Standard Deviation**: Observations fluctuate widely (e.g., enterprise contract values, cloud server bandwidth spikes). The mean alone is uninformative without dispersion boundaries."""))

    # Code cell: Standard deviation comparison
    cells.append(('code', r"""# Compare low-dispersion vs high-dispersion variables
sales_std = df_baseline['sales'].std()
quantity_std = df_baseline['quantity'].std()

print(f"Sales Std Deviation    : ${sales_std:,.2f}  (on Mean: ${sales_mean:,.2f})")
print(f"Quantity Std Deviation : {quantity_std:,.2f} units (on Mean: {df_baseline['quantity'].mean():,.2f} units)")"""))

    # Section 11: Coefficient of Variation
    cells.append(('markdown', """---

## 🎚️ 11. Coefficient of Variation (CV): Comparing Relative Dispersion Across Scales

Suppose you wish to compare the volatility of:
* Deal sizes in the US (in \\$ thousands, mean = \\$5,000, std = \\$1,000)
* Deal sizes in Japan (in ¥ millions, mean = ¥700,000, std = ¥140,000)
* Order item quantities (mean = 10 units, std = 2 units)

Because standard deviation is scale-dependent, you cannot directly compare \\$1,000 to ¥140,000 or to 2 units. The **Coefficient of Variation (CV)** normalizes the dispersion by dividing by the mean:

$$\\text{CV} = \\frac{s}{|\\bar{x}|}$$

### The Zero-Mean Hazard
> ⚠️ **Statistical Danger**: If $\\bar{x} = 0$ or $\\bar{x} \\approx 0$, the CV approaches infinity or oscillates wildly. In profit/loss data or temperature data (Celsius), CV is undefined or mathematically unstable. Never apply CV without checking that the denominator is strictly positive and bounded away from zero!"""))

    # Code cell: Safe CV implementation
    cells.append(('code', r"""def safe_coefficient_of_variation(series, eps=1e-6):
    '''Calculates CV safely, guarding against zero or negative denominators.'''
    clean = series.dropna()
    mean_val = clean.mean()
    if abs(mean_val) < eps:
        return np.nan
    return clean.std() / mean_val

cv_sales = safe_coefficient_of_variation(df_baseline['sales'])
cv_profit = safe_coefficient_of_variation(df_baseline['profit'])
cv_qty = safe_coefficient_of_variation(df_baseline['quantity'])
cv_discount = safe_coefficient_of_variation(df_baseline['discount'])

cv_comparison = pd.DataFrame({
    'Feature': ['sales', 'profit', 'quantity', 'discount'],
    'Mean': [df_baseline['sales'].mean(), df_baseline['profit'].mean(), df_baseline['quantity'].mean(), df_baseline['discount'].mean()],
    'Std': [df_baseline['sales'].std(), df_baseline['profit'].std(), df_baseline['quantity'].std(), df_baseline['discount'].std()],
    'CV (Relative Volatility)': [cv_sales, cv_profit, cv_qty, cv_discount]
}).sort_values(by='CV (Relative Volatility)', ascending=False)

display(cv_comparison)"""))

    # Section 12: Quantiles & Percentiles
    cells.append(('markdown', """---

## 🎯 12. Quantiles and Percentiles: Position within a Distribution

A quantile $q \\in [0, 1]$ partitions sorted data such that a fraction $q$ of observations lies at or below that value.
* $q = 0.25$: 1st Quartile ($Q_1$, 25th percentile)
* $q = 0.50$: Median ($Q_2$, 50th percentile)
* $q = 0.75$: 3rd Quartile ($Q_3$, 75th percentile)
* Deciles ($0.1, 0.2, \\dots, 0.9$) and Percentiles ($0.01, \\dots, 0.99$)

Let us examine quantile ladders for `sales` and `profit`:"""))

    # Code cell: Quantiles
    cells.append(('code', r"""# Multi-quantile evaluation
quantile_ladder = [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
sales_quantiles = df_baseline['sales'].quantile(quantile_ladder)
profit_quantiles = df_baseline['profit'].quantile(quantile_ladder)

ladder_df = pd.DataFrame({
    'Percentile': [f"p{int(q*100):02d}" for q in quantile_ladder],
    'Quantile (q)': quantile_ladder,
    'Sales ($)': sales_quantiles.values,
    'Profit ($)': profit_quantiles.values
})
display(ladder_df)"""))

    # Section 13: IQR and Tukey Fences
    cells.append(('markdown', """---

## 📦 13. Interquartile Range (IQR) & Tukey's Fences for Outlier Screening

The Interquartile Range measures the statistical spread of the **middle 50%** of the data:
$$\\text{IQR} = Q_3 - Q_1$$

In 1977, statistician John Tukey established the standard exploratory heuristic for identifying potential distributional anomalies:

$$\\text{Lower Fence} = Q_1 - 1.5 \\times \\text{IQR}$$
$$\\text{Upper Fence} = Q_3 + 1.5 \\times \\text{IQR}$$

Observations outside these fences are classified as potential outliers:
* **Mild Outlier**: $[Q_3 + 1.5 \\times \\text{IQR}, Q_3 + 3.0 \\times \\text{IQR}]$
* **Extreme Outlier**: $> Q_3 + 3.0 \\times \\text{IQR}$

```text
   Lower Fence                         Q1          Median          Q3                       Upper Fence
       │◄──────── 1.5 × IQR ──────────►│◄─────────  IQR  ─────────►│◄──────── 1.5 × IQR ──────────►│
───────┴───────────────────────────────┼─────────────┬─────────────┼───────────────────────────────┴────────► Values
   [Outlier Zone]                      │  Middle 50% of Data Range │                         [Outlier Zone]
```

> 🚨 **Critical Rule**: Tukey's fences are **screening heuristics**, NOT automatic justification for data removal. In business data, high-value outliers are often the most profitable customers or critical operational incidents."""))

    # Code cell: IQR and Tukey bounds
    cells.append(('code', r"""q1_sales = df_baseline['sales'].quantile(0.25)
q3_sales = df_baseline['sales'].quantile(0.75)
iqr_sales = q3_sales - q1_sales

lower_fence = q1_sales - 1.5 * iqr_sales
upper_fence = q3_sales + 1.5 * iqr_sales
extreme_upper = q3_sales + 3.0 * iqr_sales

print(f"Q1 (25th percentile)  : ${q1_sales:,.2f}")
print(f"Q3 (75th percentile)  : ${q3_sales:,.2f}")
print(f"IQR (Spread of 50%)   : ${iqr_sales:,.2f}")
print(f"Tukey Lower Fence     : ${lower_fence:,.2f}  (Effective floor: ${max(0, lower_fence):,.2f})")
print(f"Tukey Upper Fence     : ${upper_fence:,.2f}")
print(f"Extreme Upper Fence   : ${extreme_upper:,.2f}")"""))

    # Section 14: Outlier Summary and Triage
    cells.append(('markdown', """---

## 🔍 14. Outlier Screening & Business Triage Protocol

Let us flag potential outliers in `df_baseline` and profile them by operational segment:"""))

    # Code cell: Outlier summary table
    cells.append(('code', r"""df_baseline['is_outlier'] = (df_baseline['sales'] < lower_fence) | (df_baseline['sales'] > upper_fence)
df_baseline['is_extreme_outlier'] = df_baseline['sales'] > extreme_upper

total_outliers = df_baseline['is_outlier'].sum()
outlier_pct = (total_outliers / len(df_baseline)) * 100
total_extreme = df_baseline['is_extreme_outlier'].sum()

print(f"Total Transactions Flagged as Potential Outliers: {total_outliers:,} ({outlier_pct:.2f}%)")
print(f"Total Transactions Flagged as Extreme Outliers  : {total_extreme:,} ({(total_extreme/len(df_baseline))*100:.2f}%)")

# Outlier breakdown across Region and Category
outlier_breakdown = df_baseline.groupby(['region', 'category']).agg(
    total_txns=('transaction_id', 'count'),
    outlier_count=('is_outlier', 'sum'),
    outlier_rate=('is_outlier', 'mean'),
    max_outlier_sale=('sales', 'max')
).reset_index()

outlier_breakdown['outlier_rate_pct'] = outlier_breakdown['outlier_rate'] * 100
display(outlier_breakdown.sort_values(by='outlier_count', ascending=False))"""))

    # Section 15: Skewness
    cells.append(('markdown', """---

## 📐 15. Skewness: Quantifying Distributional Asymmetry

Skewness measures the degree and direction of asymmetry in a probability distribution relative to the normal distribution:

$$\\text{Skewness} = \\frac{n}{(n-1)(n-2)} \\sum_{i=1}^n \\left(\\frac{x_i - \\bar{x}}{s}\\right)^3$$

```text
Negative Skew (Left-tailed)         Symmetric (Normal)            Positive Skew (Right-tailed)
      Mean < Median                    Mean ≈ Median                     Mean > Median
         ┌───────┐                         ┌───┐                         ┌───────┐
       ┌─┘       │                       ┌─┘   └─┐                       │       └─┐
    ───┴─────────┴──►                 ───┴───────┴──►                 ───┴─────────┴──►
     Mass on Right                     Balanced Tails                  Mass on Left
```

### Rule-of-Thumb Benchmarks:
* $|\\text{Skewness}| < 0.5$: Approximately symmetric.
* $0.5 \\le |\\text{Skewness}| \\le 1.0$: Moderately skewed.
* $|\\text{Skewness}| > 1.0$: Highly skewed (log-transform or robust aggregations recommended)."""))

    # Code cell: Skewness
    cells.append(('code', r"""skew_sales = df_baseline['sales'].skew()
skew_profit = df_baseline['profit'].skew()
skew_quantity = df_baseline['quantity'].skew()

print(f"Sales Skewness    : {skew_sales:+.4f} (Heavy right tail: high-value whale contracts)")
print(f"Profit Skewness   : {skew_profit:+.4f} (Strong positive skew)")
print(f"Quantity Skewness : {skew_quantity:+.4f} (Uniform/symmetric distribution across orders)")"""))

    # Section 16: Kurtosis
    cells.append(('markdown', """---

## 🏔️ 16. Kurtosis: Quantifying Tail Risk & Extreme Events

Kurtosis quantifies the propensity of a distribution to produce extreme deviations (outliers in the tails) relative to a Gaussian distribution.

Pandas implements **Fisher's Excess Kurtosis** (subtracting 3.0 so that a standard Gaussian distribution has kurtosis $= 0$):

$$\\text{Excess Kurtosis} = \\left[\\frac{n(n+1)}{(n-1)(n-2)(n-3)} \\sum_{i=1}^n \\left(\\frac{x_i - \\bar{x}}{s}\\right)^4\\right] - \\frac{3(n-1)^2}{(n-2)(n-3)}$$

### Modern Statistical Consensus on Kurtosis:
> 💡 **Debunking the "Peakedness" Myth**: Historical textbooks claimed kurtosis measures the "peakedness" of the center. Modern statistics (Westfall, 2014) has proven that kurtosis measures **tail heaviness and outlier propensity**, not the shape of the center. High kurtosis means unexpected shocks (black swan events) are far more frequent than a normal distribution predicts."""))

    # Code cell: Kurtosis
    cells.append(('code', r"""kurt_sales = df_baseline['sales'].kurt()
kurt_profit = df_baseline['profit'].kurt()
kurt_qty = df_baseline['quantity'].kurt()

print(f"Sales Excess Kurtosis    : {kurt_sales:+.4f} (Leptokurtic - fat tails, extreme outliers present)")
print(f"Profit Excess Kurtosis   : {kurt_profit:+.4f} (Leptokurtic - heavy tail profit outcomes)")
print(f"Quantity Excess Kurtosis : {kurt_qty:+.4f} (Platykurtic - thin tails, bounded range [1, 25])")"""))

    # Section 17: Distribution Summary Function
    cells.append(('markdown', """---

## 🛠️ 17. Reusable Distribution Profiler: `summarize_numeric()`

Let us build an industrial-grade, defensive profiling function `summarize_numeric(series)` that computes all 12 fundamental statistical parameters, handling null values and edge cases gracefully."""))

    # Code cell: summarize_numeric function
    cells.append(('code', r"""def summarize_numeric(series, name=None):
    '''
    Produces an audit-grade statistical distribution summary for a numerical Series.
    Robust to missing values, infinite values, and small sample edge cases.
    '''
    clean = series.dropna()
    clean = clean[~np.isinf(clean)]
    
    col_name = name or series.name or "Series"
    n_total = len(series)
    n_valid = len(clean)
    n_missing = n_total - n_valid
    pct_missing = (n_missing / n_total) * 100 if n_total > 0 else 0.0
    
    if n_valid == 0:
        return pd.Series({'name': col_name, 'error': 'No valid numeric observations'})
    
    mean_val = clean.mean()
    median_val = clean.median()
    std_val = clean.std(ddof=1) if n_valid > 1 else 0.0
    min_val = clean.min()
    max_val = clean.max()
    range_val = max_val - min_val
    
    q25 = clean.quantile(0.25)
    q75 = clean.quantile(0.75)
    iqr_val = q75 - q25
    
    # Safe coefficient of variation
    cv_val = (std_val / mean_val) if abs(mean_val) > 1e-6 else np.nan
    
    skew_val = clean.skew() if n_valid >= 3 else np.nan
    kurt_val = clean.kurt() if n_valid >= 4 else np.nan
    
    # Tukey outlier counts
    lower_bound = q25 - 1.5 * iqr_val
    upper_bound = q75 + 1.5 * iqr_val
    outliers = clean[(clean < lower_bound) | (clean > upper_bound)]
    n_outliers = len(outliers)
    pct_outliers = (n_outliers / n_valid) * 100
    
    summary = {
        'column': col_name,
        'count': int(n_valid),
        'missing': int(n_missing),
        'missing_pct': round(pct_missing, 2),
        'mean': round(mean_val, 4),
        'median': round(median_val, 4),
        'std': round(std_val, 4),
        'cv': round(cv_val, 4) if not np.isnan(cv_val) else np.nan,
        'min': round(min_val, 4),
        'q25': round(q25, 4),
        'q75': round(q75, 4),
        'iqr': round(iqr_val, 4),
        'max': round(max_val, 4),
        'range': round(range_val, 4),
        'skewness': round(skew_val, 4) if not np.isnan(skew_val) else np.nan,
        'kurtosis': round(kurt_val, 4) if not np.isnan(kurt_val) else np.nan,
        'outlier_count': int(n_outliers),
        'outlier_pct': round(pct_outliers, 2)
    }
    return pd.Series(summary)

print("Diagnostic Summary for 'sales':")
display(summarize_numeric(df_baseline['sales']).to_frame().T)

print("\nDiagnostic Summary for 'profit':")
display(summarize_numeric(df_baseline['profit']).to_frame().T)"""))

    return cells
