"""
part06_exercises_batch1.py
Exercises 1 - 20:
- Distribution Analysis (Exercises 1 - 8)
- Transformation Selection (Exercises 9 - 16)
- Scaling Part 1 (Exercises 17 - 20)

Every exercise includes all 9 required fields:
1. Objective
2. Problem statement
3. Starter code
4. Hint
5. Expected result
6. Complete solution
7. Explanation
8. Common mistake
9. Professional insight
"""

def get_cells():
    cells = []

    # Markdown: Header for Practice Exercises
    cells.append(('markdown', """---
# 49. PRACTICE EXERCISES — PART 1 (EXERCISES 1 TO 20)

Welcome to the hands-on engineering lab. In this section, you will solve **20 rigorous, production-grade exercises** covering:
* **Distribution Analysis** (Exercises 1 to 8)
* **Transformation Selection & Implementation** (Exercises 9 to 16)
* **Feature Scaling Mechanics** (Exercises 17 to 20)

Every exercise provides complete problem specifications, executable starter code, hints, expected results, fully executed solutions, detailed explanations, common pitfalls, and professional industry insights.
"""))

    # EXERCISE 1
    cells.append(('markdown', """### Exercise 1: Sample Skewness vs Population Skewness with Bias Correction
**1. Objective**: Compute and compare unadjusted population skewness ($g_1$) and adjusted sample skewness ($G_1$) on `annual_income`.
**2. Problem Statement**: Write a function that calculates both $g_1 = \\frac{m_3}{m_2^{3/2}}$ and the sample-bias corrected $G_1 = \\frac{\\sqrt{n(n-1)}}{n-2} g_1$. Verify against `scipy.stats.skew(bias=False)`.
**3. Starter Code**:
```python
# Exercise 1 Starter
def compute_skewness_variants(x):
    # TODO: Implement g1 and G1
    pass
```
**4. Hint**: Calculate the 2nd and 3rd sample central moments $m_2 = \\frac{1}{n} \\sum (x_i - \\bar{x})^2$ and $m_3 = \\frac{1}{n} \\sum (x_i - \\bar{x})^3$.
**5. Expected Result**: A dictionary or series showing $g_1$, $G_1$, and SciPy's skew matching $G_1$ to 6 decimal places.
"""))
    cells.append(('code', """# Exercise 1 Solution
import numpy as np
import pandas as pd
from scipy import stats

def compute_skewness_variants(x):
    x_arr = np.asarray(x, dtype=float)
    n = len(x_arr)
    mean = np.mean(x_arr)
    m2 = np.mean((x_arr - mean) ** 2)
    m3 = np.mean((x_arr - mean) ** 3)
    
    # Population skewness (Fisher-Pearson)
    g1 = m3 / (m2 ** 1.5)
    
    # Adjusted sample skewness
    correction = np.sqrt(n * (n - 1.0)) / (n - 2.0)
    G1 = correction * g1
    
    scipy_unbiased = stats.skew(x_arr, bias=False)
    
    return {
        "Sample Size (n)": n,
        "Population Skew (g1)": g1,
        "Adjusted Sample Skew (G1)": G1,
        "SciPy Unbiased Skew": scipy_unbiased,
        "Absolute Difference": abs(G1 - scipy_unbiased)
    }

ex1_res = compute_skewness_variants(df["annual_income"])
for k, v in ex1_res.items():
    print(f"{k:25s} : {v}")
"""))
    cells.append(('markdown', """**7. Explanation**: Population skewness $g_1$ underestimates true skewness in finite samples. The factor $\\frac{\\sqrt{n(n-1)}}{n-2}$ provides an unbiased estimator under normality, which is why Pandas (`df.skew()`) and SciPy (`bias=False`) use $G_1$.
**8. Common Mistake**: Confusing sample standard deviation divisor ($n-1$) with moment calculations, leading to incorrect moment powers.
**9. Professional Insight**: For $n > 5,000$, the correction factor $\\approx 1.0003$, making the difference negligible. However, in small cross-validation folds or bootstrapping ($n < 50$), the bias correction is essential.
"""))

    # EXERCISE 2
    cells.append(('markdown', """---
### Exercise 2: Detecting Excess Kurtosis & Heavy Tails in Debt
**1. Objective**: Calculate Fisher's excess kurtosis and determine whether `debt` is leptokurtic ($K > 0$).
**2. Problem Statement**: Compute the sample excess kurtosis $K = \\frac{m_4}{m_2^2} - 3$ for `debt` and `credit_score`. Classify each as Leptokurtic, Mesokurtic, or Platykurtic.
**3. Starter Code**:
```python
# Exercise 2 Starter
def classify_kurtosis(series):
    # TODO: compute kurtosis and classify
    pass
```
**4. Hint**: Use `scipy.stats.kurtosis(x, fisher=True)`.
**5. Expected Result**: `debt` has substantial positive excess kurtosis (Leptokurtic, fat tails); `credit_score` has kurtosis close to 0 (Mesokurtic).
"""))
    cells.append(('code', """# Exercise 2 Solution
from scipy import stats

def classify_kurtosis(series):
    k = stats.kurtosis(series, fisher=True)
    if k > 0.5:
        category = "Leptokurtic (Heavy / Fat Tails)"
    elif k < -0.5:
        category = "Platykurtic (Light Tails / Flat)"
    else:
        category = "Mesokurtic (Normal-like Tails)"
    return {"Feature": series.name, "Excess Kurtosis": k, "Tail Type": category}

ex2_debt = classify_kurtosis(df["debt"])
ex2_credit = classify_kurtosis(df["credit_score"])

print("--- EXERCISE 2: KURTOSIS TAIL CLASSIFICATION ---")
print(ex2_debt)
print(ex2_credit)
"""))
    cells.append(('markdown', """**7. Explanation**: Fisher's excess kurtosis subtracts 3 (the kurtosis of a Gaussian). Positive excess kurtosis indicates that extreme outliers occur with far greater frequency than predicted by a normal distribution.
**8. Common Mistake**: Forgetting that Pearson kurtosis includes 3 while Fisher's excess kurtosis centers at 0.
**9. Professional Insight**: Leptokurtic features wreak havoc on OLS regression because squared error loss ($L_2$) quadratically amplifies tail events.
"""))

    # EXERCISE 3
    cells.append(('markdown', """---
### Exercise 3: Automated Skewness Categorization Pipeline
**1. Objective**: Build an automated function that categorizes features into symmetric, moderately skewed, or highly skewed.
**2. Problem Statement**: Process all numerical columns in `df` and generate a summary count of features in each category.
**3. Starter Code**:
```python
# Exercise 3 Starter
def categorize_all_skews(data):
    # TODO
    pass
```
**4. Hint**: Apply thresholds: $|S| < 0.5$ (Symmetric), $0.5 \\le |S| \\le 1.0$ (Moderate), $|S| > 1.0$ (High).
**5. Expected Result**: A table mapping each feature to its skew value and category, followed by aggregate category counts.
"""))
    cells.append(('code', """# Exercise 3 Solution
def categorize_all_skews(data):
    num_df = data.select_dtypes(include=[np.number]).drop(columns=["default_risk"], errors="ignore")
    skews = num_df.skew()
    
    categories = []
    for val in skews:
        if abs(val) < 0.5:
            categories.append("Approx. Symmetric")
        elif abs(val) <= 1.0:
            categories.append("Moderate Skew")
        else:
            categories.append("High Skew")
            
    res_df = pd.DataFrame({"Feature": skews.index, "Skewness": skews.values, "Category": categories})
    return res_df

ex3_table = categorize_all_skews(df)
print("--- EXERCISE 3: SKEWNESS CATEGORIZATION ---")
display(ex3_table.head(10))
print("\\nCategory Distribution:")
print(ex3_table["Category"].value_counts())
"""))
    cells.append(('markdown', """**7. Explanation**: Categorizing features by skewness allows automated routing into appropriate preprocessor pipelines.
**8. Common Mistake**: Applying strict skewness thresholds to count variables without checking whether they are Poisson-distributed.
**9. Professional Insight**: Use this programmatic taxonomy to auto-generate the `ColumnTransformer` routing in production workflows.
"""))

    # EXERCISE 4
    cells.append(('markdown', """---
### Exercise 4: Detecting Multimodal Distributions via KDE Peak Analysis
**1. Objective**: Detect whether a continuous feature is unimodal or multimodal.
**2. Problem Statement**: Use Gaussian KDE on a 1D grid to count local density maxima (peaks) for `account_balance`.
**3. Starter Code**:
```python
# Exercise 4 Starter
from scipy.stats import gaussian_kde
def count_kde_peaks(series, grid_points=500):
    # TODO
    pass
```
**4. Hint**: Find where the discrete first derivative of the KDE density changes from positive to negative.
**5. Expected Result**: Identifies peaks in `account_balance` (e.g. overdraft peak near 0 and main positive balance peak).
"""))
    cells.append(('code', """# Exercise 4 Solution
from scipy.stats import gaussian_kde

def count_kde_peaks(series, grid_points=500):
    sample = series.dropna().sample(min(10000, len(series)), random_state=42).values
    kde = gaussian_kde(sample)
    x_grid = np.linspace(sample.min(), sample.max(), grid_points)
    density = kde(x_grid)
    
    # Identify local maxima: d(density)/dx changes sign from + to -
    diffs = np.diff(density)
    peak_indices = np.where((diffs[:-1] > 0) & (diffs[1:] < 0))[0] + 1
    
    peak_locations = x_grid[peak_indices]
    return {
        "Feature": series.name,
        "Peak Count": len(peak_indices),
        "Peak Locations": peak_locations.round(2)
    }

ex4_res = count_kde_peaks(df["account_balance"])
print("--- EXERCISE 4: KDE PEAK DETECTION ---")
print(ex4_res)
"""))
    cells.append(('markdown', """**7. Explanation**: Standard unimodal power transforms (Box-Cox, Yeo-Johnson) assume an underlying unimodal Gaussian target. Multimodal distributions often indicate latent customer sub-populations.
**8. Common Mistake**: Overfitting KDE bandwidth, causing tiny sample ripples to be misidentified as genuine distribution modes.
**9. Professional Insight**: When multimodality is detected, consider Gaussian Mixture clustering or quantile transformation rather than simple log transforms.
"""))

    # EXERCISE 5
    cells.append(('markdown', """---
### Exercise 5: Computing ECDF Quantile Values
**1. Objective**: Calculate exact quantile coordinates from an Empirical Cumulative Distribution Function without parametric assumptions.
**2. Problem Statement**: Write a function to return the value at cumulative probabilities $p = [0.10, 0.25, 0.50, 0.75, 0.90, 0.99]$ for `monthly_spend`.
**3. Starter Code**:
```python
# Exercise 5 Starter
def compute_ecdf_quantiles(series, probs=[0.1, 0.5, 0.9]):
    # TODO
    pass
```
**4. Hint**: Use `np.percentile(series, [p * 100 for p in probs])`.
**5. Expected Result**: Clean DataFrame mapping probabilities to dollar amounts.
"""))
    cells.append(('code', """# Exercise 5 Solution
def compute_ecdf_quantiles(series, probs=[0.10, 0.25, 0.50, 0.75, 0.90, 0.99]):
    vals = np.percentile(series, [p * 100 for p in probs])
    return pd.DataFrame({"Cumulative Probability (p)": probs, "Value ($)": vals.round(2)})

ex5_res = compute_ecdf_quantiles(df["monthly_spend"])
print("--- EXERCISE 5: ECDF QUANTILES ---")
display(ex5_res)
"""))
    cells.append(('markdown', """**7. Explanation**: ECDFs provide order-statistic mappings directly from empirical data without imposing any shape constraints.
**8. Common Mistake**: Sorting the array manually without handling duplicate values or NaN entries.
**9. Professional Insight**: The ECDF is the theoretical foundation of Scikit-Learn's `QuantileTransformer`.
"""))

    # EXERCISE 6
    cells.append(('markdown', """---
### Exercise 6: Calculating Bowley's Non-Parametric Quartile Skewness
**1. Objective**: Compute Bowley's Skewness coefficient, a robust outlier-resistant measure of asymmetry.
**2. Problem Statement**: Implement Bowley's Skewness: $B = \\frac{Q_3 + Q_1 - 2 Q_2}{Q_3 - Q_1}$. Compare it against Pearson's moment skewness for `debt`.
**3. Starter Code**:
```python
# Exercise 6 Starter
def bowley_skewness(series):
    # TODO
    pass
```
**4. Hint**: $Q_1, Q_2, Q_3$ are the 25th, 50th, and 75th percentiles.
**5. Expected Result**: $B \\in [-1, 1]$. For `debt`, $B > 0$, confirming right skew independently of extreme tail values.
"""))
    cells.append(('code', """# Exercise 6 Solution
def bowley_skewness(series):
    q1, q2, q3 = np.percentile(series, [25, 50, 75])
    iqr = q3 - q1
    if iqr == 0:
        return 0.0
    b_skew = (q3 + q1 - 2.0 * q2) / iqr
    return {
        "Q1": q1, "Median (Q2)": q2, "Q3": q3,
        "Bowley Skewness": b_skew,
        "Pearson Moment Skewness": series.skew()
    }

ex6_res = bowley_skewness(df["debt"])
print("--- EXERCISE 6: BOWLEY QUARTILE SKEWNESS ---")
for k, v in ex6_res.items():
    print(f"{k:25s} : {v:.4f}" if isinstance(v, float) else f"{k:25s} : {v}")
"""))
    cells.append(('markdown', """**7. Explanation**: Moment-based skewness involves cubing deviations ($(x - \\mu)^3$), making it hyper-sensitive to a single extreme outlier. Bowley's skewness relies entirely on quartiles, yielding a robust measure bounded strictly in $[-1, 1]$.
**8. Common Mistake**: Dividing by $(Q_3 + Q_1)$ instead of $IQR = Q_3 - Q_1$.
**9. Professional Insight**: When Bowley skewness is near 0 but Pearson skewness is $> 5$, the asymmetry is driven entirely by extreme outliers rather than core distributional shape.
"""))

    # EXERCISE 7
    cells.append(('markdown', """---
### Exercise 7: Variance-to-Mean Ratio (Dispersion Index) for Count Data
**1. Objective**: Diagnose whether discrete features are Poisson ($\text{VMR} \\approx 1$) or overdispersed ($\text{VMR} > 1$).
**2. Problem Statement**: Calculate the Index of Dispersion $D = \\frac{\\sigma^2}{\\mu}$ for `transaction_count` and `support_calls`.
**3. Starter Code**:
```python
# Exercise 7 Starter
def dispersion_index(series):
    # TODO
    pass
```
**4. Hint**: $D = \\text{Var}(X) / \\text{Mean}(X)$.
**5. Expected Result**: `transaction_count` has $D \\approx 1.0$; zero-inflated `support_calls` exhibits overdispersion ($D > 1.2$).
"""))
    cells.append(('code', """# Exercise 7 Solution
def dispersion_index(series):
    m = series.mean()
    v = series.var()
    d = v / m if m != 0 else np.nan
    status = "Equidispersed (Poisson)" if abs(d - 1.0) < 0.15 else ("Overdispersed" if d > 1.15 else "Underdispersed")
    return {"Feature": series.name, "Mean": m, "Variance": v, "VMR": d, "Diagnosis": status}

ex7_tc = dispersion_index(df["transaction_count"])
ex7_sc = dispersion_index(df["support_calls"])

print("--- EXERCISE 7: COUNT DISPERSION INDEX ---")
print(ex7_tc)
print(ex7_sc)
"""))
    cells.append(('markdown', """**7. Explanation**: A standard Poisson process requires equality of mean and variance. When $\\text{VMR} > 1$, the feature is overdispersed (often due to zero-inflation), indicating that a square root transform may be insufficient and `log1p` is preferred.
**8. Common Mistake**: Dividing standard deviation by the mean (which is the Coefficient of Variation, $CV$), rather than variance.
**9. Professional Insight**: In generalized linear modeling (GLM), overdispersed counts violate Poisson assumptions, requiring Negative Binomial modeling.
"""))

    # EXERCISE 8
    cells.append(('markdown', """---
### Exercise 8: Percentile Gap Ratio Analysis for Extreme Tail Detection
**1. Objective**: Quantify tail stretching by calculating the ratio between the $99^{\\text{th}}-90^{\\text{th}}$ percentile gap and the $90^{\\text{th}}-50^{\\text{th}}$ percentile gap.
**2. Problem Statement**: Compute $\\text{Gap Ratio} = \\frac{P_{99} - P_{90}}{P_{90} - P_{50}}$ across all numerical features.
**3. Starter Code**:
```python
# Exercise 8 Starter
def tail_gap_ratio(df):
    # TODO
    pass
```
**4. Hint**: Gaussian distributions have a predictable gap ratio $\\approx 0.81$. Ratios $> 2.0$ indicate severe tail stretching.
**5. Expected Result**: A sorted DataFrame showing `debt` and `customer_lifetime_value` with high gap ratios.
"""))
    cells.append(('code', """# Exercise 8 Solution
def tail_gap_ratio(data_df):
    num_cols = data_df.select_dtypes(include=[np.number]).columns.drop("default_risk", errors="ignore")
    records = []
    for col in num_cols:
        s = data_df[col]
        p50, p90, p99 = np.percentile(s, [50, 90, 99])
        denom = p90 - p50
        ratio = (p99 - p90) / denom if denom != 0 else np.nan
        records.append({"Feature": col, "P50": p50, "P90": p90, "P99": p99, "Tail Gap Ratio": ratio})
        
    return pd.DataFrame(records).sort_values(by="Tail Gap Ratio", ascending=False).reset_index(drop=True)

ex8_res = tail_gap_ratio(df)
print("--- EXERCISE 8: PERCENTILE TAIL GAP RATIO ANALYSIS ---")
display(ex8_res.round(2).head(8))
"""))
    cells.append(('markdown', """**7. Explanation**: The tail gap ratio reveals whether the top $9\\%$ of data ($P_{90}$ to $P_{99}$) spans an exponentially wider range than the top half of the body ($P_{50}$ to $P_{90}$).
**8. Common Mistake**: Using $P_{100}$ (maximum) instead of $P_{99}$, which makes the metric unstable to individual single-sample outliers.
**9. Professional Insight**: Features with Tail Gap Ratio $> 3.0$ almost always benefit from logarithmic or power transformations prior to linear modeling.
"""))

    # EXERCISES 9 TO 16: TRANSFORMATION SELECTION
    # EXERCISE 9
    cells.append(('markdown', """---
### Exercise 9: Implementing Safe Log1p vs Naive Log on Zero-Inflated Feature
**1. Objective**: Prove that `np.log` fails on `discount_amount` while `np.log1p` executes safely.
**2. Problem Statement**: Transform `discount_amount` using both functions. Count resulting `-inf` and `NaN` values.
**3. Starter Code**:
```python
# Exercise 9 Starter
def test_log_variants(series):
    # TODO
    pass
```
**4. Hint**: Use `np.isneginf()`.
**5. Expected Result**: `np.log` generates thousands of `-inf` entries; `np.log1p` generates exactly 0 non-finite values.
"""))
    cells.append(('code', """# Exercise 9 Solution
def test_log_variants(series):
    with np.errstate(divide='ignore'):
        res_log = np.log(series)
    res_log1p = np.log1p(series)
    
    return {
        "Total Count": len(series),
        "Zeros in Raw": int((series == 0).sum()),
        "np.log -inf Count": int(np.isneginf(res_log).sum()),
        "np.log NaN Count": int(np.isnan(res_log).sum()),
        "np.log1p -inf Count": int(np.isneginf(res_log1p).sum()),
        "np.log1p NaN Count": int(np.isnan(res_log1p).sum()),
        "np.log1p Min Value": float(res_log1p.min())
    }

ex9_res = test_log_variants(df["discount_amount"])
print("--- EXERCISE 9: LOG VS LOG1P ON ZERO-INFLATED DATA ---")
for k, v in ex9_res.items():
    print(f"{k:25s} : {v}")
"""))
    cells.append(('markdown', """**7. Explanation**: Since $\\ln(0) = -\\infty$, standard `np.log` corrupts any zero-bearing vector. `np.log1p` computes $\\ln(1 + x)$, mapping $0 \\to 0$.
**8. Common Mistake**: Adding an arbitrary small epsilon like `np.log(x + 1e-6)`, which maps $0 \\to \\ln(10^{-6}) = -13.8$, creating an artificial extreme outlier at the bottom!
**9. Professional Insight**: Always use `np.log1p` instead of ad-hoc epsilon additions for non-negative data with zeros.
"""))

    # EXERCISE 10
    cells.append(('markdown', """---
### Exercise 10: Square-Root Transformation & Poisson Variance Homogenization
**1. Objective**: Empirically verify that $\\sqrt{X}$ stabilizes the variance of Poisson counts.
**2. Problem Statement**: Group `transaction_count` into 5 decile bins of customer age. Compare the variance of raw counts vs $\\sqrt{\\text{counts}}$ across bins.
**3. Starter Code**:
```python
# Exercise 10 Starter
def test_variance_stabilization(df):
    # TODO
    pass
```
**4. Hint**: Use `pd.qcut(df['age'], 5)` and compute group variances.
**5. Expected Result**: Raw variance fluctuates; square-root variance remains nearly constant across all age groups.
"""))
    cells.append(('code', """# Exercise 10 Solution
def test_variance_stabilization(data_df):
    df_temp = data_df[["age", "transaction_count"]].copy()
    df_temp["age_bin"] = pd.qcut(df_temp["age"], q=5)
    df_temp["tc_sqrt"] = np.sqrt(df_temp["transaction_count"])
    
    group_stats = df_temp.groupby("age_bin", observed=True).agg(
        raw_variance=("transaction_count", "var"),
        sqrt_variance=("tc_sqrt", "var")
    )
    return group_stats

ex10_res = test_variance_stabilization(df)
print("--- EXERCISE 10: VARIANCE STABILIZATION ACROSS AGE COHORTS ---")
display(ex10_res.round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: Poisson variance scales directly with the mean (heteroscedasticity). The square-root transformation stabilizes the variance to $\\approx 0.25$, satisfying the homoscedasticity assumption of regression.
**8. Common Mistake**: Applying square root to negative numbers without taking absolute values or filtering.
**9. Professional Insight**: In computer vision and count modeling, the Anscombe transform $2\\sqrt{x + 3/8}$ stabilizes Poisson variance even more precisely for small counts.
"""))

    # EXERCISE 11
    cells.append(('markdown', """---
### Exercise 11: Sign-Preserving Symmetric Logarithm
**1. Objective**: Implement a sign-preserving logarithm $f(x) = \\text{sign}(x) \\cdot \\ln(1 + |x|)$ and evaluate its inverse.
**2. Problem Statement**: Write a Scikit-Learn compliant function with forward and inverse transformations. Test on `account_balance`.
**3. Starter Code**:
```python
# Exercise 11 Starter
def symlog_forward(x):
    # TODO
    pass
def symlog_inverse(x):
    # TODO
    pass
```
**4. Hint**: Use `np.sign(x) * np.log1p(np.abs(x))` and `np.sign(y) * np.expm1(np.abs(y))`.
**5. Expected Result**: Preserves signs, compresses positive and negative extremes, and inverts back with zero reconstruction error.
"""))
    cells.append(('code', """# Exercise 11 Solution
def symlog_forward(x):
    x_arr = np.asarray(x, dtype=float)
    return np.sign(x_arr) * np.log1p(np.abs(x_arr))

def symlog_inverse(y):
    y_arr = np.asarray(y, dtype=float)
    return np.sign(y_arr) * np.expm1(np.abs(y_arr))

test_vals = np.array([-5000.0, -100.0, 0.0, 100.0, 50000.0])
forward_vals = symlog_forward(test_vals)
recovered_vals = symlog_inverse(forward_vals)

ex11_df = pd.DataFrame({
    "Original": test_vals,
    "Symlog Transformed": forward_vals.round(4),
    "Recovered": recovered_vals.round(2),
    "Error": np.abs(test_vals - recovered_vals)
})

print("--- EXERCISE 11: SIGN-PRESERVING SYMMETRIC LOGARITHM ---")
display(ex11_df)
"""))
    cells.append(('markdown', """**7. Explanation**: Symmetric log provides continuous compression for both positive gains and negative losses while keeping $0$ anchored at $0.0$.
**8. Common Mistake**: Implementing $\\text{sign}(x) \\ln(|x|)$, which evaluates to $-\\infty$ when $|x| = 0$!
**9. Professional Insight**: Matplotlib uses this exact mathematical formula for `ax.set_yscale('symlog')`.
"""))

    # EXERCISE 12
    cells.append(('markdown', """---
### Exercise 12: Box-Cox Lambda Estimation via Profile Log-Likelihood
**1. Objective**: Estimate the optimal Box-Cox parameter $\\hat{\\lambda}$ manually using SciPy and compare with Scikit-Learn.
**2. Problem Statement**: Use `scipy.stats.boxcox` on `annual_income` to find $\\hat{\\lambda}$. Verify against `PowerTransformer(method="box-cox")`.
**3. Starter Code**:
```python
# Exercise 12 Starter
from scipy.stats import boxcox
# TODO: Compare lambda
```
**4. Hint**: `boxcox(x)[1]` returns optimal lambda.
**5. Expected Result**: Both methods estimate identical optimal $\\lambda$ (approximately $0.0$, indicating a log transform).
"""))
    cells.append(('code', """# Exercise 12 Solution
from scipy.stats import boxcox
from sklearn.preprocessing import PowerTransformer

# 1. SciPy Box-Cox
transformed_scipy, lambda_scipy = boxcox(df["annual_income"])

# 2. Scikit-Learn PowerTransformer
pt_bc = PowerTransformer(method="box-cox")
pt_bc.fit(df[["annual_income"]])
lambda_sklearn = pt_bc.lambdas_[0]

print("--- EXERCISE 12: BOX-COX OPTIMAL LAMBDA ESTIMATION ---")
print(f"SciPy Estimated Lambda        : {lambda_scipy:.6f}")
print(f"Scikit-Learn Estimated Lambda : {lambda_sklearn:.6f}")
print(f"Absolute Difference           : {abs(lambda_scipy - lambda_sklearn):.8f}")
print(f"Interpretation: Lambda is near 0.0, confirming lognormal data!")
"""))
    cells.append(('markdown', """**7. Explanation**: Box-Cox scans $\\lambda$ to maximize the Gaussian profile log-likelihood $L(\\lambda) = -\\frac{n}{2} \\ln(\\hat{\\sigma}^2(\\lambda)) + (\\lambda - 1) \\sum \\ln(x_i)$.
**8. Common Mistake**: Passing negative or zero values to Box-Cox, which crashes with `ValueError`.
**9. Professional Insight**: If $\\hat{\\lambda} \\approx 0.00 \\pm 0.05$, adopting an exact `np.log1p` is often preferred in production for simplicity and lower inference latency.
"""))

    # EXERCISE 13
    cells.append(('markdown', """---
### Exercise 13: Yeo-Johnson Power Transformation on Mixed-Sign Balances
**1. Objective**: Apply Yeo-Johnson to a mixed-sign feature and verify skewness reduction.
**2. Problem Statement**: Fit `PowerTransformer(method="yeo-johnson")` on `account_balance`. Print optimal $\\lambda$ and before/after skewness.
**3. Starter Code**:
```python
# Exercise 13 Starter
from sklearn.preprocessing import PowerTransformer
# TODO
```
**4. Hint**: Ensure input is 2D: `df[['account_balance']]`.
**5. Expected Result**: Skewness drops from $> 1.0$ to near $0.0$.
"""))
    cells.append(('code', """# Exercise 13 Solution
from sklearn.preprocessing import PowerTransformer

pt_yj_ex = PowerTransformer(method="yeo-johnson", standardize=True)
bal_yj = pt_yj_ex.fit_transform(df[["account_balance"]]).flatten()

print("--- EXERCISE 13: YEO-JOHNSON TRANSFORMATION ---")
print(f"Feature: account_balance (Contains negatives and zeros)")
print(f"Optimal Lambda (λ)     : {pt_yj_ex.lambdas_[0]:.4f}")
print(f"Raw Skewness           : {df['account_balance'].skew():.4f}")
print(f"Transformed Skewness   : {pd.Series(bal_yj).skew():.4f}")
print(f"Transformed Mean       : {bal_yj.mean():.4f} (Standardized to 0)")
print(f"Transformed Std Dev    : {bal_yj.std():.4f} (Standardized to 1)")
"""))
    cells.append(('markdown', """**7. Explanation**: Yeo-Johnson applies different branches for positive vs negative numbers, maintaining monotonicity across zero without requiring ad-hoc shifting.
**8. Common Mistake**: Assuming Yeo-Johnson cannot standardize; `standardize=True` centers and rescales automatically.
**9. Professional Insight**: In automated AutoML systems, Yeo-Johnson is typically the default power transformer because it never throws errors on negative values.
"""))

    # EXERCISE 14
    cells.append(('markdown', """---
### Exercise 14: Quantile Transformation to Uniform vs Normal Distribution
**1. Objective**: Transform `loan_amount` using `QuantileTransformer` to both uniform and normal profiles.
**2. Problem Statement**: Fit two `QuantileTransformer` objects. Plot histograms of the outputs to verify shape.
**3. Starter Code**:
```python
# Exercise 14 Starter
from sklearn.preprocessing import QuantileTransformer
# TODO
```
**4. Hint**: Use `output_distribution="uniform"` and `output_distribution="normal"`.
**5. Expected Result**: Uniform output has a flat density between $[0, 1]$; normal output forms a symmetric bell curve centered at $0$.
"""))
    cells.append(('code', """# Exercise 14 Solution
from sklearn.preprocessing import QuantileTransformer
import matplotlib.pyplot as plt
import seaborn as sns

qt_u = QuantileTransformer(output_distribution="uniform", n_quantiles=1000, random_state=42)
qt_n = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)

loan_u = qt_u.fit_transform(df[["loan_amount"]]).flatten()
loan_n = qt_n.fit_transform(df[["loan_amount"]]).flatten()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
sns.histplot(loan_u, ax=axes[0], color="#ff7f0e", bins=30)
axes[0].set_title(f"Uniform Quantile Transform\\nMin: {loan_u.min():.2f} | Max: {loan_u.max():.2f}")

sns.histplot(loan_n, kde=True, ax=axes[1], color="#2ca02c", bins=30)
axes[1].set_title(f"Normal Quantile Transform\\nMean: {loan_n.mean():.2f} | Std: {loan_n.std():.2f}")

plt.tight_layout()
plt.show()
"""))
    cells.append(('markdown', """**7. Explanation**: Quantile transformation inverts the empirical CDF through target quantile functions. Normal output maps through the Gaussian quantile function $\\Phi^{-1}(p)$.
**8. Common Mistake**: Setting `n_quantiles` larger than the number of training samples, which raises an error.
**9. Professional Insight**: Uniform quantile mapping is especially popular in neural networks and gradient boosting to enforce robust rank-based features.
"""))

    # EXERCISE 15
    cells.append(('markdown', """---
### Exercise 15: Diagnosing Quantile Clamping on Out-of-Bounds Observations
**1. Objective**: Empirically measure the clamping artifact when test values exceed the training maximum in `QuantileTransformer`.
**2. Problem Statement**: Fit `QuantileTransformer` on `annual_income` (training split). Evaluate test samples at $2\\times, 5\\times, 10\\times$ the training maximum.
**3. Starter Code**:
```python
# Exercise 15 Starter
# TODO: evaluate clamping
```
**4. Hint**: Notice that all out-of-bounds test samples receive the identical maximum transformed value.
**5. Expected Result**: All extreme values receive identical mapped output ($1.0$ for uniform, $\\approx 5.2$ for normal).
"""))
    cells.append(('code', """# Exercise 15 Solution
from sklearn.preprocessing import QuantileTransformer

tr_income = df["annual_income"].head(10000).values.reshape(-1, 1)
tr_max = tr_income.max()

qt_test = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=42)
qt_test.fit(tr_income)

shock_test = np.array([tr_max, tr_max * 1.5, tr_max * 5.0, tr_max * 20.0]).reshape(-1, 1)
shock_mapped = qt_test.transform(shock_test).flatten()

ex15_df = pd.DataFrame({
    "Test Income ($)": shock_test.flatten(),
    "Relative to Train Max": shock_test.flatten() / tr_max,
    "Transformed Normal Score": shock_mapped.round(4)
})

print("--- EXERCISE 15: QUANTILE TRANSFORMER EXTRAPOLATION CLAMPING ---")
display(ex15_df)
"""))
    cells.append(('markdown', """**7. Explanation**: Because `QuantileTransformer` relies on empirical ranks, it cannot extrapolate beyond the empirical cumulative distribution bounds $[0, 1]$. All values $> X_{\\text{train, max}}$ are clamped to $1.0$.
**8. Common Mistake**: Assuming `QuantileTransformer` scales smoothly into extreme tails like parametric log transforms.
**9. Professional Insight**: In domains with severe open-ended tail risk (credit default, fraud, catastrophe insurance), clamping destroys the ability to distinguish massive risks from moderate risks.
"""))

    # EXERCISE 16
    cells.append(('markdown', """---
### Exercise 16: Comparing Non-Linear Power Transformation vs Log1p on Pareto Debt
**1. Objective**: Benchmark whether Box-Cox / Yeo-Johnson achieves superior symmetry compared to standard `np.log1p` on Pareto distributed `debt`.
**2. Problem Statement**: Compute skewness and kurtosis for raw, `log1p`, Box-Cox, and Yeo-Johnson on `debt`.
**3. Starter Code**:
```python
# Exercise 16 Starter
# TODO: Compare transforms
```
**4. Hint**: Use `df['debt']` and evaluate all 4 methods.
**5. Expected Result**: A table comparing skewness and kurtosis across all 4 representations.
"""))
    cells.append(('code', """# Exercise 16 Solution
from sklearn.preprocessing import PowerTransformer

debt_data = df[["debt"]]

d_raw = debt_data["debt"]
d_log = np.log1p(d_raw)
d_bc = PowerTransformer(method="box-cox").fit_transform(debt_data).flatten()
d_yj = PowerTransformer(method="yeo-johnson").fit_transform(debt_data).flatten()

ex16_table = pd.DataFrame([
    {"Method": "Raw Data", "Skewness": d_raw.skew(), "Excess Kurtosis": d_raw.kurtosis()},
    {"Method": "Log1p", "Skewness": d_log.skew(), "Excess Kurtosis": d_log.kurtosis()},
    {"Method": "Box-Cox", "Skewness": pd.Series(d_bc).skew(), "Excess Kurtosis": pd.Series(d_bc).kurtosis()},
    {"Method": "Yeo-Johnson", "Skewness": pd.Series(d_yj).skew(), "Excess Kurtosis": pd.Series(d_yj).kurtosis()}
])

print("--- EXERCISE 16: PARETO DEBT TRANSFORMATION BENCHMARK ---")
display(ex16_table.round(4))
"""))
    cells.append(('markdown', """**7. Explanation**: For Pareto distributions ($f(x) \\propto x^{-\\alpha}$), Box-Cox and Yeo-Johnson estimate $\\lambda \\approx 0$, converging closely to the logarithmic mapping.
**8. Common Mistake**: Choosing Box-Cox over Log1p when the parameter difference is statistically indistinguishable, adding computational overhead without practical benefit.
**9. Professional Insight**: When Box-Cox estimates $\\lambda \\in [-0.05, 0.05]$, senior engineers often prefer `log1p` because it is computationally faster and natively invertible without saving transformer state.
"""))

    # EXERCISES 17 TO 20: SCALING
    # EXERCISE 17
    cells.append(('markdown', """---
### Exercise 17: Implementing Z-Score Standardization from First Principles
**1. Objective**: Build a custom `ManualStandardScaler` class implementing `fit` and `transform` methods without Scikit-Learn.
**2. Problem Statement**: Ensure training means and standard deviations are saved during `fit` and applied consistently during `transform`.
**3. Starter Code**:
```python
# Exercise 17 Starter
class ManualStandardScaler:
    # TODO
    pass
```
**4. Hint**: Save `self.mean_` and `self.scale_`. Add a small $\\epsilon = 1e-8$ to avoid division by zero.
**5. Expected Result**: Transformed output matches `sklearn.preprocessing.StandardScaler` to 8 decimal places.
"""))
    cells.append(('code', """# Exercise 17 Solution
from sklearn.preprocessing import StandardScaler

class ManualStandardScaler:
    def __init__(self, eps=1e-8):
        self.eps = eps
        self.mean_ = None
        self.scale_ = None
        
    def fit(self, X):
        X_arr = np.asarray(X, dtype=float)
        self.mean_ = np.mean(X_arr, axis=0)
        self.scale_ = np.std(X_arr, axis=0)
        # Avoid division by zero for constant features
        self.scale_[self.scale_ == 0] = self.eps
        return self
        
    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return (X_arr - self.mean_) / self.scale_
        
    def fit_transform(self, X):
        return self.fit(X).transform(X)

# Verification
sample_X = df[["age", "credit_score", "annual_income"]].head(100).values

manual_scaler = ManualStandardScaler().fit(sample_X)
sklearn_scaler = StandardScaler().fit(sample_X)

man_out = manual_scaler.transform(sample_X)
skl_out = sklearn_scaler.transform(sample_X)

max_diff = np.max(np.abs(man_out - skl_out))
print("--- EXERCISE 17: MANUAL STANDARD SCALER VERIFICATION ---")
print(f"Max Absolute Discrepancy with Scikit-Learn: {max_diff:.10e}")
"""))
    cells.append(('markdown', """**7. Explanation**: Z-score standardization subtracts the mean vector and divides by the standard deviation vector element-wise.
**8. Common Mistake**: Recomputing $\\mu$ and $\\sigma$ during `transform`, leaking test distribution parameters.
**9. Professional Insight**: In real-time edge inference (C++ or embedded Python), deploying this lightweight explicit formula avoids heavy dependencies on the full Scikit-Learn library.
"""))

    # EXERCISE 18
    cells.append(('markdown', """---
### Exercise 18: Evaluating MinMaxScaler Range Compression under an Outlier
**1. Objective**: Measure how a single extreme outlier shrinks the effective dynamic range of normal data under `MinMaxScaler`.
**2. Problem Statement**: Generate 100 observations uniformly in $[10, 50]$. Append an outlier of $5,000$. Measure the new range of the original 100 observations after scaling.
**3. Starter Code**:
```python
# Exercise 18 Starter
from sklearn.preprocessing import MinMaxScaler
# TODO
```
**4. Hint**: Normal range is $(x_{\\text{scaled, max, normal}} - x_{\\text{scaled, min, normal}})$.
**5. Expected Result**: The effective span of the 100 normal observations collapses to less than $1\\%$ of the $[0, 1]$ interval.
"""))
    cells.append(('code', """# Exercise 18 Solution
from sklearn.preprocessing import MinMaxScaler

np.random.seed(42)
normal_pts = np.random.uniform(10, 50, size=100)
outlier_pt = np.array([5000.0])
combined_pts = np.concatenate([normal_pts, outlier_pt]).reshape(-1, 1)

mms_ex18 = MinMaxScaler()
scaled_all = mms_ex18.fit_transform(combined_pts).flatten()

normal_scaled = scaled_all[:-1]
normal_span = normal_scaled.max() - normal_scaled.min()

print("--- EXERCISE 18: MINMAX SCALER OUTLIER COLLAPSE ---")
print(f"Original Normal Span       : {normal_pts.max() - normal_pts.min():.2f}")
print(f"Scaled Normal Min          : {normal_scaled.min():.6f}")
print(f"Scaled Normal Max          : {normal_scaled.max():.6f}")
print(f"Effective Normal Span [0,1]: {normal_span:.6f} ({normal_span*100:.2f}% of total range)")
"""))
    cells.append(('markdown', """**7. Explanation**: $x_{\\text{scaled}} = \\frac{x - 10}{5000 - 10}$. The denominator is inflated by the outlier, crushing all non-outliers into a fraction of a percent.
**8. Common Mistake**: Using `MinMaxScaler` on data with open-ended, heavy-tailed financial features.
**9. Professional Insight**: Use `MinMaxScaler` only when physical or domain boundaries exist (e.g. image pixel intensities $[0, 255]$, test scores $[0, 100]$).
"""))

    # EXERCISE 19
    cells.append(('markdown', """---
### Exercise 19: Implementing RobustScaler using Median and IQR
**1. Objective**: Implement `RobustScaler` manually and verify against Scikit-Learn.
**2. Problem Statement**: Build a class computing $x_{\\text{robust}} = \\frac{x - \\text{median}}{IQR}$ where $IQR = Q_3 - Q_1$. Verify on `debt`.
**3. Starter Code**:
```python
# Exercise 19 Starter
class ManualRobustScaler:
    # TODO
    pass
```
**4. Hint**: Use `np.percentile(x, [25, 50, 75], axis=0)`.
**5. Expected Result**: Perfect alignment with `sklearn.preprocessing.RobustScaler`.
"""))
    cells.append(('code', """# Exercise 19 Solution
from sklearn.preprocessing import RobustScaler

class ManualRobustScaler:
    def __init__(self):
        self.center_ = None
        self.scale_ = None
        
    def fit(self, X):
        X_arr = np.asarray(X, dtype=float)
        q25, q50, q75 = np.percentile(X_arr, [25, 50, 75], axis=0)
        self.center_ = q50
        self.scale_ = q75 - q25
        return self
        
    def transform(self, X):
        X_arr = np.asarray(X, dtype=float)
        return (X_arr - self.center_) / self.scale_

sample_debt = df[["debt"]].head(500).values

man_rs = ManualRobustScaler().fit(sample_debt)
skl_rs = RobustScaler().fit(sample_debt)

man_out = man_rs.transform(sample_debt)
skl_out = skl_rs.transform(sample_debt)

print("--- EXERCISE 19: MANUAL ROBUST SCALER VERIFICATION ---")
print(f"Max Absolute Discrepancy: {np.max(np.abs(man_out - skl_out)):.10e}")
print(f"Learned Median (Center) : {man_rs.center_[0]:.2f}")
print(f"Learned IQR (Scale)     : {man_rs.scale_[0]:.2f}")
"""))
    cells.append(('markdown', """**7. Explanation**: `RobustScaler` centers on the sample median ($50\\%$ breakdown point) and scales by the interquartile range ($25\\%$ to $75\\%$), making it immune to extreme tail contamination.
**8. Common Mistake**: Using standard deviation instead of $IQR$, destroying the robustness of the estimator.
**9. Professional Insight**: When combining data from multiple noisy sensors or market volatility regimes, `RobustScaler` provides the most stable scaling foundation.
"""))

    # EXERCISE 20
    cells.append(('markdown', """---
### Exercise 20: Outlier Propagation Comparison across Scalers
**1. Objective**: Quantitatively compare how outliers manifest after applying `StandardScaler`, `MinMaxScaler`, and `RobustScaler`.
**2. Problem Statement**: For `debt`, calculate the maximum scaled value and the percentage of samples falling within $[-2, +2]$ under all three scalers.
**3. Starter Code**:
```python
# Exercise 20 Starter
# TODO: Compare outlier propagation
```
**4. Hint**: Filter scaled arrays where `(arr >= -2) & (arr <= 2)`.
**5. Expected Result**: `RobustScaler` concentrates the vast majority of regular points comfortably within $[-2, +2]$ while isolating extreme outliers in the far tail ($> 20.0$).
"""))
    cells.append(('code', """# Exercise 20 Solution
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

debt_vals = df[["debt"]].values

scl_ss = StandardScaler().fit_transform(debt_vals).flatten()
scl_mms = MinMaxScaler().fit_transform(debt_vals).flatten()
scl_rs = RobustScaler().fit_transform(debt_vals).flatten()

ex20_table = pd.DataFrame([
    {
        "Scaler": "StandardScaler",
        "Max Scaled Value": scl_ss.max(),
        "Pct in [-2, +2]": ((scl_ss >= -2) & (scl_ss <= 2)).mean() * 100
    },
    {
        "Scaler": "MinMaxScaler",
        "Max Scaled Value": scl_mms.max(),
        "Pct in [0, 0.2]": ((scl_mms >= 0) & (scl_mms <= 0.2)).mean() * 100
    },
    {
        "Scaler": "RobustScaler",
        "Max Scaled Value": scl_rs.max(),
        "Pct in [-2, +2]": ((scl_rs >= -2) & (scl_rs <= 2)).mean() * 100
    }
])

print("--- EXERCISE 20: OUTLIER PROPAGATION ACROSS SCALERS ---")
display(ex20_table.round(2))
"""))
    cells.append(('markdown', """**7. Explanation**: `StandardScaler` allows extreme outliers to inflate the standard deviation, pulling the scaled representation of normal points artificially close to 0. `RobustScaler` preserves the true distance of normal data while cleanly separating outliers.
**8. Common Mistake**: Believing `RobustScaler` clips or removes outliers; it only prevents them from corrupting the scaling parameters.
**9. Professional Insight**: Pair `RobustScaler` with Huber Loss or quantile loss in regression models for an outlier-resilient pipeline.
"""))

    return cells
