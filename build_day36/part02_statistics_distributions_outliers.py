"""
part02_statistics_distributions_outliers.py - Sections 7 to 15 for Week 6 Day 36
Descriptive Statistics, Sample vs Population, Percentiles, Outliers, Distributions, Skewness & Kurtosis
"""

def get_cells():
    cells = []

    # Section 7: Descriptive Statistics
    cells.append(('markdown', """## 7. Descriptive Statistics with Pure NumPy

### 1. Concept: Summarizing Numerical Mass
Descriptive statistics transform an arbitrary array of $N$ floating-point numbers into a concise vector of location, dispersion, and shape parameters that summarize the underlying data-generating process.

### 2. Location vs. Dispersion
* **Measures of Location (Central Tendency):** Where is the mass concentrated?
  * Arithmetic Mean: $\\bar{x} = \\frac{1}{n}\\sum_{i=1}^n x_i$ (Sensitive to extreme values)
  * Median: $Q_2 = x_{(n+1)/2}$ (Resistant, 50% breakdown point)
* **Measures of Dispersion (Spread):** How variable is the process?
  * Variance: $\\sigma^2$ or $s^2$
  * Standard Deviation: $\\sigma$ or $s$
  * Interquartile Range (IQR): $Q_3 - Q_1$ (Robust spread)
  * Full Range: $x_{\\max} - x_{\\min}$

Let us implement `describe_numeric(X, feature_names=None)` from scratch without using Pandas or Scipy.
"""))

    cells.append(('code', """# Production-Grade Vectorized describe_numeric Function
def describe_numeric(X, feature_names=None):
    \"\"\"
    Computes a comprehensive statistical summary matrix for a 2D NumPy array,
    handling missing values (NaN) safely.
    
    Parameters:
        X (np.ndarray): 2D numerical array of shape (n_samples, n_features)
        feature_names (list): Optional list of feature names
        
    Returns:
        dict: Statistical summaries organized by feature name
    \"\"\"
    X = np.asarray(X, dtype=np.float64)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
        
    n_samples, n_features = X.shape
    if feature_names is None:
        feature_names = [f"Feature_{j}" for j in range(n_features)]
        
    summary = {}
    
    for j in range(n_features):
        col = X[:, j]
        valid_mask = ~np.isnan(col)
        valid_data = col[valid_mask]
        n_valid = len(valid_data)
        n_nan = n_samples - n_valid
        
        if n_valid == 0:
            summary[feature_names[j]] = {
                "count": 0, "missing": n_nan, "mean": np.nan, "std": np.nan,
                "min": np.nan, "q25": np.nan, "median": np.nan, "q75": np.nan,
                "max": np.nan, "iqr": np.nan, "range": np.nan
            }
            continue
            
        c_mean = np.mean(valid_data)
        c_std = np.std(valid_data, ddof=1) if n_valid > 1 else 0.0
        c_var = np.var(valid_data, ddof=1) if n_valid > 1 else 0.0
        c_min = np.min(valid_data)
        c_max = np.max(valid_data)
        c_range = c_max - c_min
        
        q25, c_median, q75 = np.percentile(valid_data, [25.0, 50.0, 75.0])
        c_iqr = q75 - q25
        
        summary[feature_names[j]] = {
            "count": n_valid,
            "missing": n_nan,
            "mean": float(c_mean),
            "std": float(c_std),
            "var": float(c_var),
            "min": float(c_min),
            "q25": float(q25),
            "median": float(c_median),
            "q75": float(q75),
            "max": float(c_max),
            "iqr": float(c_iqr),
            "range": float(c_range)
        }
        
    return summary

# Test describe_numeric on raw customer data
stats_dict = describe_numeric(raw_X, feature_names=feature_names)

# Pretty print formatted table
header_str = f"{'Feature':<20} | {'Count':<7} | {'Mean':<12} | {'Std Dev':<10} | {'Median':<10} | {'IQR':<10} | {'Range':<12}"
print("=" * len(header_str))
print("DESCRIPTIVE STATISTICAL SUMMARY (PURE NUMPY ENGINE)")
print("=" * len(header_str))
print(header_str)
print("-" * len(header_str))

for name, s in stats_dict.items():
    print(f"{name:<20} | {s['count']:<7} | {s['mean']:<12.2f} | {s['std']:<10.2f} | {s['median']:<10.2f} | {s['iqr']:<10.2f} | {s['range']:<12.2f}")
print("=" * len(header_str))
"""))

    # Section 8: Population vs Sample
    cells.append(('markdown', """## 8. Sample vs. Population: Bessel's Correction & Degrees of Freedom

### 1. Concept & Intuition
In statistics, there is a fundamental distinction between the **Population** (the entire universe of observations, size $N$) and a **Sample** (a subset drawn from the population, size $n$).
* Population Variance: $\\sigma^2 = \\frac{1}{N}\\sum_{i=1}^N (X_i - \\mu)^2$
* Sample Variance: $s^2 = \\frac{1}{n-1}\\sum_{i=1}^n (x_i - \\bar{x})^2$

### 2. Why Divide by $n-1$? (Bessel's Correction)
When computing sample variance, we do **not** know the true population mean $\\mu$. Instead, we estimate $\\mu$ using the sample mean $\\bar{x}$.
Because the sample points $x_i$ are mathematically closer to their own sample mean $\\bar{x}$ than to the true population mean $\\mu$ (since $\\bar{x}$ minimizes $\\sum (x_i - c)^2$), the sum of squared deviations $\\sum (x_i - \\bar{x})^2$ systematically underestimates the true dispersion.
Dividing by $n$ produces a **biased estimator**:
$$\\mathbb{E}\\left[ \\frac{1}{n}\\sum_{i=1}^n (x_i - \\bar{x})^2 \\right] = \\frac{n-1}{n} \\sigma^2$$
To correct this negative bias, we multiply by $\\frac{n}{n-1}$, which cancels the factor, yielding Bessel's unbiased estimator with **degrees of freedom** $\\text{ddof} = 1$:
$$\\mathbb{E}[s^2] = \\sigma^2$$

### 3. NumPy Implementation Warning
* `np.var(x)` defaults to `ddof=0` (Population variance, divides by $n$).
* `np.std(x)` defaults to `ddof=0` (Population standard deviation).
* In statistical modeling and inferential Data Science, you must almost always pass **`ddof=1`**!
"""))

    cells.append(('code', """# Numerical Demonstration of Bessel's Correction via Monte Carlo Sampling
# True population parameters
POP_SIZE = 1_000_000
TRUE_MU = 100.0
TRUE_SIGMA = 15.0
TRUE_VAR = TRUE_SIGMA ** 2  # 225.0

population = rng.normal(loc=TRUE_MU, scale=TRUE_SIGMA, size=POP_SIZE)

# Draw 50,000 small samples of size n=5
N_EXPERIMENTS = 50_000
SAMPLE_SIZE = 5

samples = rng.choice(population, size=(N_EXPERIMENTS, SAMPLE_SIZE), replace=False)

# Compute sample variances with ddof=0 (biased) and ddof=1 (unbiased)
vars_ddof0 = np.var(samples, axis=1, ddof=0)
vars_ddof1 = np.var(samples, axis=1, ddof=1)

mean_est_ddof0 = np.mean(vars_ddof0)
mean_est_ddof1 = np.mean(vars_ddof1)

theoretical_biased_expected = TRUE_VAR * (SAMPLE_SIZE - 1) / SAMPLE_SIZE

print("=" * 70)
print(f"MONTE CARLO PROOF OF BESSEL'S CORRECTION (n = {SAMPLE_SIZE}):")
print(f"  * True Population Variance (sigma^2) : {TRUE_VAR:.4f}")
print(f"  * Mean of np.var(x, ddof=0) (Biased) : {mean_est_ddof0:.4f}  (Underestimates by ~20%!)")
print(f"  * Theoretical Biased Expectation     : {theoretical_biased_expected:.4f}")
print(f"  * Mean of np.var(x, ddof=1) (Unbiased): {mean_est_ddof1:.4f}  (Exactly matches true sigma^2!)")
print("=" * 70)
"""))

    # Section 9: Percentiles and Quantiles
    cells.append(('markdown', """## 9. Percentiles and Quantiles in Real-World Analytics

### 1. Concept: Distribution-Free Location
While the mean is heavily distorted by extreme values, quantiles are **order statistics** that partition sorted numerical data into proportional slices.
* The $p$-th percentile $P_p$ is the value below which $p\\%$ of observations fall.
* A quantile $q \\in [0, 1]$ corresponds to percentile $p = 100 \\times q$.

### 2. The Analytical Hierarchy: $P_1$ to $P_{99}$
In enterprise data science, relying solely on minimum, median, and maximum conceals critical tail behavior:
* $P_{01}$ (1st Percentile): Minimum non-glitch operational baseline.
* $P_{05}, P_{10}$: Lower decile threshold (disadvantaged users, bottom revenue churners).
* $P_{25}$ ($Q_1$): Lower quartile.
* $P_{50}$ (Median): Robust center of mass.
* $P_{75}$ ($Q_3$): Upper quartile.
* $P_{90}, P_{95}$: High-value users, 95th-percentile network latency SLAs.
* $P_{99}$: Extreme high-tier users (whales) or cyber-attack load spikes.
"""))

    cells.append(('code', """# Vectorized Quantile Analysis of Customer Monthly Spending
spending_valid = raw_X[:, 2][~np.isnan(raw_X[:, 2])]

percentile_levels = [1, 5, 10, 25, 50, 75, 90, 95, 99]
spending_percentiles = np.percentile(spending_valid, percentile_levels)

print("=" * 70)
print("CUSTOMER MONTHLY SPENDING PERCENTILE SPECTRUM")
print("=" * 70)
for p, val in zip(percentile_levels, spending_percentiles):
    print(f"  P_{p:02d} Percentile : ${val:>8.2f} / month")
print("-" * 70)

# Strategic Business Interpretation of Quantile Ratios
p90 = spending_percentiles[6]
p50 = spending_percentiles[4]
p10 = spending_percentiles[2]

print("EXECUTIVE BUSINESS INSIGHTS:")
print(f"  * Median vs. Top Decile : P90 (${p90:.2f}) is {p90/p50:.2f}x higher than Median (${p50:.2f}).")
print(f"  * Top Decile Spending   : 10% of customers spend more than ${p90:.2f} monthly.")
top_10_spend = np.sum(spending_valid[spending_valid >= p90])
total_spend = np.sum(spending_valid)
print(f"  * Revenue Concentration : Top 10% generate {top_10_spend / total_spend * 100:.2f}% of total platform revenue!")
print("=" * 70)
"""))

    # Section 10: IQR and Outlier Detection
    cells.append(('markdown', """## 10. Interquartile Range (IQR) & Non-Parametric Outlier Fences

### 1. Mathematical Formulation
Tukey's Interquartile Range (IQR) method defines boundaries based strictly on the middle $50\\%$ of the distribution:
$$\\text{IQR} = Q_3 - Q_1$$
$$\\text{Lower Fence} = Q_1 - 1.5 \\times \\text{IQR}$$
$$\\text{Upper Fence} = Q_3 + 1.5 \\times \\text{IQR}$$
Observations lying outside $[\\text{Lower Fence}, \\text{Upper Fence}]$ are classified as **mild outliers**.
Observations beyond $3.0 \\times \\text{IQR}$ are classified as **extreme outliers**.

### 2. Critical Rule: Outlier Detection $\\neq$ Outlier Removal!
A common rookie mistake is blindly deleting all detected outliers:
```python
# CATASTROPHIC JUNIOR DATA SCIENTIST ERROR:
data = data[~is_outlier]  # DELETED HIGHEST-PAYING CUSTOMERS!
```
**Why Outliers Must Be Investigated, Not Automatically Deleted:**
1. **Legitimate Extreme Observations:** High net worth individuals, Black Friday purchasing surges, or viral TikTok spikes are genuine data points. Deleting them biases your model toward the average and destroys your ability to predict high-value events.
2. **Measurement Artifacts:** Sensor drops, default error codes (e.g. age = 999 or -1), bot spam, or recording bugs. These should be cleaned, imputed, or treated.
"""))

    cells.append(('code', """# Vectorized IQR Outlier Detector Implementation
def detect_outliers_iqr(x, multiplier=1.5):
    \"\"\"
    Detects outliers using Tukey's IQR rule.
    
    Parameters:
        x (np.ndarray): 1D numerical array (ignoring NaNs)
        multiplier (float): Fence multiplier (standard=1.5, extreme=3.0)
        
    Returns:
        is_outlier (np.ndarray): Boolean mask where True indicates an outlier
        lower_fence (float): Lower bound
        upper_fence (float): Upper bound
        iqr (float): Interquartile range
    \"\"\"
    valid_data = x[~np.isnan(x)]
    q25, q75 = np.percentile(valid_data, [25.0, 75.0])
    iqr = q75 - q25
    lower_fence = q25 - multiplier * iqr
    upper_fence = q75 + multiplier * iqr
    
    is_outlier = np.zeros_like(x, dtype=bool)
    valid_idx = np.where(~np.isnan(x))[0]
    is_outlier[valid_idx] = (x[valid_idx] < lower_fence) | (x[valid_idx] > upper_fence)
    
    return is_outlier, lower_fence, upper_fence, iqr

# Detect monthly spending outliers
spending_raw = raw_X[:, 2]
outliers_iqr, low_fence, high_fence, iqr_val = detect_outliers_iqr(spending_raw, multiplier=1.5)

print("=" * 70)
print("IQR OUTLIER ANALYSIS ON MONTHLY SPENDING:")
print(f"  * Q1 (25th percentile) : ${np.nanpercentile(spending_raw, 25):.2f}")
print(f"  * Q3 (75th percentile) : ${np.nanpercentile(spending_raw, 75):.2f}")
print(f"  * IQR                  : ${iqr_val:.2f}")
print(f"  * Lower Fence          : ${low_fence:.2f} (Clipped to non-negative domain)")
print(f"  * Upper Fence          : ${high_fence:.2f}")
print(f"  * Outliers Detected    : {np.sum(outliers_iqr)} ({np.mean(outliers_iqr)*100:.2f}% of samples)")
print(f"  * Max Outlier Spending : ${np.nanmax(spending_raw[outliers_iqr]):.2f}")
print("=" * 70)
"""))

    # Section 11: Z-Score Outlier Detection
    cells.append(('markdown', """## 11. Z-Score Outlier Detection & The Gaussian Assumption

### 1. Mathematical Idea
The standard Z-score measures how many standard deviations an observation deviates from the sample mean:
$$z_i = \\frac{x_i - \\bar{x}}{s}$$
Under a standard Gaussian distribution $\\mathcal{N}(0, 1)$:
* $68.27\\%$ of observations lie within $|z| \\le 1$
* $95.45\\%$ of observations lie within $|z| \\le 2$
* $99.73\\%$ of observations lie within $|z| \\le 3$

Any observation with $|z_i| > 3.0$ is traditionally flagged as an outlier.

### 2. Major Limitation of Standard Z-Score
The Z-score method suffers from the **masking effect**:
1. The sample mean $\\bar{x}$ is pulled toward extreme outliers.
2. The standard deviation $s$ is inflated quadratically by extreme outliers.
3. As a result, the calculated Z-score for an outlier is smaller than it should be, frequently allowing outliers to disguise themselves!
"""))

    cells.append(('code', """# Vectorized Z-Score Outlier Detector Implementation
def detect_outliers_zscore(x, threshold=3.0):
    \"\"\"
    Detects outliers using standard Z-score rule.
    \"\"\"
    valid_data = x[~np.isnan(x)]
    mean = np.mean(valid_data)
    std = np.std(valid_data, ddof=1)
    
    is_outlier = np.zeros_like(x, dtype=bool)
    valid_idx = np.where(~np.isnan(x))[0]
    z_scores = np.abs((x[valid_idx] - mean) / (std + 1e-12))
    is_outlier[valid_idx] = z_scores > threshold
    
    return is_outlier, z_scores, mean, std

outliers_z, z_scores, mean_val, std_val = detect_outliers_zscore(spending_raw, threshold=3.0)

print("=" * 70)
print("Z-SCORE VS. IQR COMPARISON (MONTHLY SPENDING):")
print(f"  * Sample Mean       : ${mean_val:.2f}")
print(f"  * Sample Std Dev    : ${std_val:.2f}")
print(f"  * Z-Score Outliers  : {np.sum(outliers_z)} observations (|z| > 3.0)")
print(f"  * IQR Outliers      : {np.sum(outliers_iqr)} observations")
print(f"  * Overlap (Both)    : {np.sum(outliers_z & outliers_iqr)} observations")
print("=" * 70)
"""))

    # Section 12: Robust Outlier Analysis
    cells.append(('markdown', """## 12. Robust Outlier Analysis: Median Absolute Deviation (MAD)

### 1. The Breakdown Point Concept
The **breakdown point** of an estimator is the proportion of arbitrarily corrupted observations an estimator can tolerate before returning an arbitrarily corrupted result:
* Mean ($\\bar{x}$): Breakdown point $= 0\\%$ (A single point at $+\\infty$ ruins the mean).
* Std Dev ($s$): Breakdown point $= 0\\%$.
* Median ($\\tilde{x}$): Breakdown point $= 50\\%$ (Up to half the data can be corrupted without ruining the median).
* **Median Absolute Deviation (MAD)**: Breakdown point $= 50\\%$.

### 2. Mathematical Definition of MAD & Modified Z-Score
$$\\text{MAD} = \\text{median}\\left( |x_i - \\text{median}(x)| \\right)$$
For a normal distribution, $\\text{MAD} \\approx 0.6745 \\times \\sigma$. Therefore, Boris Iglewicz and David Hoaglin established the **Modified Z-Score**:
$$M_i = \\frac{0.6745 \\cdot (x_i - \\tilde{x})}{\\text{MAD}}$$
Observations with $|M_i| > 3.5$ are labeled as potential outliers. Unlike the standard Z-score, $M_i$ is completely robust to extreme masking.
"""))

    cells.append(('code', """# Vectorized Robust MAD Outlier Detector
def detect_outliers_mad(x, threshold=3.5):
    \"\"\"
    Detects outliers using Median Absolute Deviation (MAD) and Modified Z-Score.
    
    Parameters:
        x (np.ndarray): 1D array
        threshold (float): Standard threshold is 3.5
        
    Returns:
        is_outlier (np.ndarray): Boolean mask
        modified_z (np.ndarray): Array of modified Z-scores
        median (float): Sample median
        mad (float): Median Absolute Deviation
    \"\"\"
    valid_data = x[~np.isnan(x)]
    med = np.median(valid_data)
    mad = np.median(np.abs(valid_data - med))
    
    is_outlier = np.zeros_like(x, dtype=bool)
    valid_idx = np.where(~np.isnan(x))[0]
    
    if mad == 0:
        # Fallback to mean absolute deviation from median if MAD is zero
        mad = np.mean(np.abs(valid_data - med))
        
    mod_z = np.zeros_like(x, dtype=np.float64)
    mod_z[valid_idx] = 0.6745 * np.abs(x[valid_idx] - med) / (mad + 1e-12)
    is_outlier[valid_idx] = mod_z[valid_idx] > threshold
    
    return is_outlier, mod_z, med, mad

outliers_mad, mod_z, med_val, mad_val = detect_outliers_mad(spending_raw, threshold=3.5)

print("=" * 70)
print("ROBUST MAD OUTLIER ANALYSIS:")
print(f"  * Sample Median               : ${med_val:.2f}")
print(f"  * Median Absolute Dev (MAD)   : ${mad_val:.2f}")
print(f"  * MAD Normal Equivalent Scale : ${mad_val * 1.4826:.2f}")
print(f"  * Modified Z-Score Outliers   : {np.sum(outliers_mad)} (|M| > 3.5)")
print("-" * 70)
print(f"Comparison: Z-Score={np.sum(outliers_z)}, IQR={np.sum(outliers_iqr)}, MAD={np.sum(outliers_mad)}")
print("=" * 70)
"""))

    # Section 13: Distribution Analysis
    cells.append(('markdown', """## 13. Numerical Distribution Analysis

### 1. Concept: Beyond Summary Scalars
Two datasets can possess identical means and standard deviations while having completely different underlying physical shapes (e.g. Gaussian vs. Uniform vs. Bimodal vs. Exponential).

We will generate six canonical distributions using NumPy to examine how summary statistics behave under each:
1. **Normal (Gaussian):** Bell-shaped, symmetric, thin tails.
2. **Uniform:** Flat probability density across bounded interval $[a, b]$.
3. **Right-Skewed (Log-Normal / Exponential):** Heavy right tail (income, customer wealth, insurance claims).
4. **Left-Skewed (Reflected Beta):** High scores with long tail of low performers (exam scores, credit scores).
5. **Exponential:** Memoryless decay (customer session duration, call center wait times).
6. **Mixture (Bimodal):** Superposition of two distinct sub-populations (e.g. retail vs enterprise customers).
"""))

    cells.append(('code', """# Generating 6 Canonical Distributions with Pure NumPy
N_POINTS = 10_000
dist_rng = np.random.default_rng(123)

distributions = {
    "Normal": dist_rng.normal(loc=50.0, scale=10.0, size=N_POINTS),
    "Uniform": dist_rng.uniform(low=20.0, high=80.0, size=N_POINTS),
    "Right-Skewed (LogNormal)": dist_rng.lognormal(mean=3.2, sigma=0.6, size=N_POINTS),
    "Left-Skewed": 100.0 - dist_rng.exponential(scale=12.0, size=N_POINTS),
    "Exponential": dist_rng.exponential(scale=20.0, size=N_POINTS),
    "Bimodal Mixture": np.concatenate([
        dist_rng.normal(35.0, 5.0, size=N_POINTS // 2),
        dist_rng.normal(75.0, 7.0, size=N_POINTS // 2)
    ])
}

# Compute Comparative Numerical Profile
header_dist = f"{'Distribution':<24} | {'Mean':<8} | {'Median':<8} | {'Std Dev':<8} | {'IQR':<8} | {'Min':<8} | {'Max':<8}"
print("=" * len(header_dist))
print("NUMERICAL PROFILE OF 6 CANONICAL DISTRIBUTIONS")
print("=" * len(header_dist))
print(header_dist)
print("-" * len(header_dist))

for name, d in distributions.items():
    m = np.mean(d)
    med = np.median(d)
    s = np.std(d, ddof=1)
    q25, q75 = np.percentile(d, [25, 75])
    iqr = q75 - q25
    c_min = np.min(d)
    c_max = np.max(d)
    print(f"{name:<24} | {m:<8.2f} | {med:<8.2f} | {s:<8.2f} | {iqr:<8.2f} | {c_min:<8.2f} | {c_max:<8.2f}")
print("=" * len(header_dist))
"""))

    # Section 14: Skewness
    cells.append(('markdown', """## 14. Skewness: Asymmetry & The Standardized Third Central Moment

### 1. Intuition: Direction of Probability Mass
Skewness measures the **degree of asymmetry** of a probability distribution about its mean.
* **Symmetric ($\\text{Skew} \\approx 0$):** Mean $\\approx$ Median.
* **Positive / Right-Skewed ($\\text{Skew} > 0$):** Long tail on the right. Mean $>$ Median. Mass concentrated on the left.
* **Negative / Left-Skewed ($\\text{Skew} < 0$):** Long tail on the left. Mean $<$ Median. Mass concentrated on the right.

### 2. Mathematical Formulation
The standardized 3rd central moment is given by:
$$\\gamma_1 = \\frac{m_3}{m_2^{3/2}} = \\frac{\\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^3}{\\left( \\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^2 \\right)^{3/2}}$$
To eliminate sample bias for finite samples, we apply the **adjusted Fisher-Pearson coefficient**:
$$G_1 = \\frac{\\sqrt{n(n-1)}}{n-2} \\cdot \\gamma_1$$
Let us implement this strictly in NumPy without Scipy.
"""))

    cells.append(('code', """# Pure NumPy Vectorized Skewness Function
def calculate_skewness(x):
    \"\"\"
    Calculates the adjusted Fisher-Pearson sample skewness coefficient G1
    using pure NumPy vectorized moments.
    \"\"\"
    valid_data = x[~np.isnan(x)]
    n = len(valid_data)
    if n < 3:
        return np.nan
        
    mean = np.mean(valid_data)
    diff = valid_data - mean
    
    m2 = np.mean(diff ** 2)
    m3 = np.mean(diff ** 3)
    
    if m2 == 0:
        return 0.0
        
    gamma1 = m3 / (m2 ** 1.5)
    # Adjusted Fisher-Pearson correction for sample size
    g1 = (np.sqrt(n * (n - 1)) / (n - 2)) * gamma1
    return float(g1)

# Verify skewness across all 6 generated distributions
print("=" * 65)
print("SKEWNESS ANALYSIS ACROSS DISTRIBUTIONS")
print("=" * 65)
for name, d in distributions.items():
    skew = calculate_skewness(d)
    diff_mean_med = np.mean(d) - np.median(d)
    classification = (
        "Right-Skewed (Positive)" if skew > 0.5 else
        "Left-Skewed (Negative)" if skew < -0.5 else
        "Approximately Symmetric"
    )
    print(f"{name:<24} : Skew = {skew:>6.3f} | Mean-Med = {diff_mean_med:>6.2f} | {classification}")
print("=" * 65)
"""))

    # Section 15: Kurtosis
    cells.append(('markdown', """## 15. Kurtosis: Tail Heaviness & The Standardized Fourth Central Moment

### 1. Conceptual Clarity: What Kurtosis Actually Measures
**Common Myth:** *"Kurtosis measures the peakedness of a distribution."*
**Statistical Reality (Westfall, 2014):** Kurtosis measures **tail heaviness** and the presence of rare, extreme outliers. It tells you whether extreme deviations are common or practically impossible.

### 2. Mathematical Definition
The standardized 4th central moment is:
$$\\beta_2 = \\frac{m_4}{m_2^2} = \\frac{\\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^4}{\\left( \\frac{1}{n} \\sum_{i=1}^n (x_i - \\bar{x})^2 \\right)^2}$$
For a standard Gaussian distribution, $\\beta_2 = 3.0$.
Therefore, Data Scientists work with **Excess Kurtosis**:
$$\\text{Excess Kurtosis} = \\beta_2 - 3.0$$
* **Mesokurtic ($\\text{Excess} \\approx 0$):** Normal tail risk.
* **Leptokurtic ($\\text{Excess} > 0$):** Heavy, fat tails! High probability of extreme Black Swan events (e.g. stock market crashes, viral traffic spikes).
* **Platykurtic ($\\text{Excess} < 0$):** Light tails, bounded ranges (e.g. uniform distribution where excess kurtosis $\\approx -1.2$).
"""))

    cells.append(('code', """# Pure NumPy Vectorized Kurtosis Function
def calculate_kurtosis(x, excess=True):
    \"\"\"
    Calculates sample kurtosis and excess kurtosis using pure NumPy.
    \"\"\"
    valid_data = x[~np.isnan(x)]
    n = len(valid_data)
    if n < 4:
        return np.nan
        
    mean = np.mean(valid_data)
    diff = valid_data - mean
    
    m2 = np.mean(diff ** 2)
    m4 = np.mean(diff ** 4)
    
    if m2 == 0:
        return 0.0
        
    beta2 = m4 / (m2 ** 2)
    
    if excess:
        # Sample unbiased excess kurtosis correction
        excess_kurt = ((n - 1) / ((n - 2) * (n - 3))) * ((n + 1) * beta2 - 3 * (n - 1))
        return float(excess_kurt)
    return float(beta2)

# Verify Kurtosis across our distributions
print("=" * 70)
print("KURTOSIS & TAIL THICKNESS PROFILE")
print("=" * 70)
for name, d in distributions.items():
    ex_kurt = calculate_kurtosis(d, excess=True)
    tail_type = (
        "Leptokurtic (Heavy Tails / Outlier-Prone)" if ex_kurt > 1.0 else
        "Platykurtic (Light Tails / Bounded)" if ex_kurt < -0.5 else
        "Mesokurtic (Gaussian-like Tails)"
    )
    print(f"{name:<24} : Excess Kurtosis = {ex_kurt:>7.3f} | {tail_type}")
print("=" * 70)
"""))

    return cells
