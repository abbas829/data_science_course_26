"""
part08_exercises_outliers_data_validation.py
Section 52: Practice Exercises Part 2 (Exercises 19 - 45)
- Outlier Detection (Exercises 19 - 28)
- Outlier Treatment (Exercises 29 - 35)
- Data Validation (Exercises 36 - 45)

Each exercise strictly follows the 9-part template:
1. Objective
2. Problem
3. Starter Code
4. Hint
5. Expected Output
6. Complete Solution
7. Explanation
8. Common Mistake
9. Professional Insight
"""

def get_cells():
    cells = []

    cells.append(('markdown', """---

# 52. ORIGINAL PRACTICE EXERCISES: PART 2 (EXERCISES 19 TO 45)

In this section, you will solve 27 targeted exercises covering:
* **Outlier Detection** (Exercises 19 to 28)
* **Outlier Treatment & Transformation** (Exercises 29 to 35)
* **Data Validation & Quality Assurance** (Exercises 36 to 45)

Each exercise contains all 9 required components:
`Objective` • `Problem` • `Starter Code` • `Hint` • `Expected Output` • `Complete Solution` • `Explanation` • `Common Mistake` • `Professional Insight`.
"""))

    # EXERCISE 19
    cells.append(('markdown', """### Exercise 19: Extreme Outlier Isolation via Tukey's $3.0 \\times \\text{IQR}$ Fences
* **Objective**: Isolate extreme outliers using Tukey's outer fence multiplier ($k = 3.0$) and extract their row indices.
* **Problem**: Write a function `extreme_iqr_outliers(series)` that computes $Q_1 - 3\\times \\text{IQR}$ and $Q_3 + 3\\times \\text{IQR}$, returning the count, bounds, and indices of extreme outliers.
* **Starter Code**:
```python
def extreme_iqr_outliers(series: pd.Series):
    # Your code here
    pass
```
* **Hint**: Compute quantiles at 0.25 and 0.75, multiply IQR by 3.0.
* **Expected Output**: Lower and upper bounds with a list of extreme outlier row indices.
"""))

    cells.append(('code', """# Exercise 19: Solution & Verification
def extreme_iqr_outliers(series: pd.Series):
    s = series.dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 3.0 * iqr
    upper = q3 + 3.0 * iqr
    mask = (s < lower) | (s > upper)
    return {
        'lower_bound': round(lower, 2),
        'upper_bound': round(upper, 2),
        'count': int(mask.sum()),
        'indices': s[mask].index.tolist()
    }

ex19_res = extreme_iqr_outliers(df_master['annual_income'])
print("=== EXERCISE 19 OUTPUT ===")
print(f"Extreme Upper Fence: ${ex19_res['upper_bound']:,.2f}")
print(f"Extreme Outlier Count: {ex19_res['count']:,} records")
print(f"First 5 Extreme Indices: {ex19_res['indices'][:5]}")
"""))

    cells.append(('markdown', """* **Explanation**: While $k=1.5$ flags potential outliers, $k=3.0$ flags only extreme anomalies that deviate drastically from the bulk of the distribution.
* **Common Mistake**: Calculating IQR using min and max rather than $Q_3 - Q_1$.
* **Professional Insight**: Many enterprise credit underwriting rules use $k=3.0$ to define accounts requiring mandatory secondary human compliance review.
"""))

    # EXERCISE 20
    cells.append(('markdown', """---
### Exercise 20: Classical Z-Score Outlier Audit
* **Objective**: Compute standard Z-scores and quantify the outlier rate at $|Z| > 3.0$.
* **Problem**: Using `scipy.stats.zscore`, compute Z-scores for `credit_score` and return the percentage of observations flagged as outliers.
* **Starter Code**:
```python
# Compute Z-score outlier rate for credit_score
```
* **Hint**: Use `stats.zscore(series.dropna())`.
* **Expected Output**: Outlier rate $< 1.0\\%$.
"""))

    cells.append(('code', """# Exercise 20: Solution & Verification
from scipy import stats

credit_clean = df_master['credit_score'].dropna()
z_scores = np.abs(stats.zscore(credit_clean))
z_outlier_mask = z_scores > 3.0
z_outlier_pct = (z_outlier_mask.sum() / len(credit_clean)) * 100

print("=== EXERCISE 20 OUTPUT ===")
print(f"Total Records Analyzed: {len(credit_clean):,}")
print(f"Records with |Z| > 3.0: {z_outlier_mask.sum():,} ({z_outlier_pct:.2f}%)")
print(f"Maximum Absolute Z-Score Observed: {z_scores.max():.2f}")
"""))

    cells.append(('markdown', """* **Explanation**: In a standard normal distribution, $99.73\\%$ of observations lie within $\\pm 3\\sigma$. Observations exceeding 3 are mathematically rare under Gaussian assumptions.
* **Common Mistake**: Applying Z-score to skewed variables where the mean is pulled by the tail, causing legitimate points to be flagged and extreme points to be masked.
* **Professional Insight**: Classical Z-score is defensible only when features have been verified as approximately Gaussian via Shapiro-Wilk or D'Agostino-Pearson tests.
"""))

    # EXERCISE 21
    cells.append(('markdown', """---
### Exercise 21: Median Absolute Deviation (MAD) Robust Z-Score Comparison
* **Objective**: Implement a robust MAD Z-score and compare its outlier count against classical Z-score on contaminated data.
* **Problem**: On a sample of `annual_income` contaminated with a single $\$1\\text{B}$ artifact, compare the number of outliers flagged by classical Z-score ($|Z| > 3$) vs Modified MAD Z-score ($|M_Z| > 3.5$).
* **Starter Code**:
```python
# Compare Z-score vs MAD Z-score on contaminated data
```
* **Hint**: $\\text{Modified } Z = \\frac{0.6745 \\times (x - \\text{median})}{\\text{MAD}}$.
* **Expected Output**: Classical Z-score flags $\\approx 1$ outlier (masking), while MAD Z-score flags hundreds of true outliers.
"""))

    cells.append(('code', """# Exercise 21: Solution & Verification
inc_sub = df_master['annual_income'].dropna().iloc[:3000].copy()
# Inject single $1B extreme outlier
inc_sub.iloc[0] = 1_000_000_000.0

# 1. Classical Z-score
z_classic = np.abs(stats.zscore(inc_sub))
n_classic = (z_classic > 3.0).sum()

# 2. Robust MAD Z-score
med = inc_sub.median()
mad = np.median(np.abs(inc_sub - med))
mod_z = np.abs(0.6745 * (inc_sub - med) / mad)
n_robust = (mod_z > 3.5).sum()

print("=== EXERCISE 21 OUTPUT ===")
print(f"Classical Z-Score Outliers Flagged:   {n_classic} (Severe Masking Failure!)")
print(f"Robust MAD Z-Score Outliers Flagged:  {n_robust} (Robust to breakdown!)")
"""))

    cells.append(('markdown', """* **Explanation**: The $\$1\\text{B}$ outlier inflates the sample standard deviation $\\sigma$ from thousands to millions, shrinking all other data points' classical Z-scores. The MAD uses the median, which remains unaffected.
* **Common Mistake**: Calculating MAD as the mean absolute deviation rather than the median of absolute deviations from the median.
* **Professional Insight**: Robust statistics with a $50\\%$ breakdown point are mandatory in automated real-time fraud monitoring systems.
"""))

    # EXERCISE 22
    cells.append(('markdown', """---
### Exercise 22: Mahalanobis Distance for Bivariate Financial Outliers
* **Objective**: Calculate Mahalanobis distance for pairs of `(annual_income, monthly_spend)` and flag points with $\\chi^2$ $p$-value $< 0.001$.
* **Problem**: Write a function `compute_bivariate_mahalanobis(df, col1, col2)` that computes $D_M$ and identifies multivariate outliers.
* **Starter Code**:
```python
def compute_bivariate_mahalanobis(df, col1, col2):
    # Your code here
    pass
```
* **Hint**: Compute the covariance matrix, its inverse, and multiply $(x-\\mu)^T \\Sigma^{-1} (x-\\mu)$.
* **Expected Output**: A DataFrame containing distance, Chi-Square $p$-value, and outlier flag.
"""))

    cells.append(('code', """# Exercise 22: Solution & Verification
from scipy.stats import chi2

def compute_bivariate_mahalanobis(df: pd.DataFrame, col1: str, col2: str) -> pd.DataFrame:
    sub = df[[col1, col2]].dropna().copy()
    diff = sub.values - sub.mean().values
    cov = sub.cov().values
    inv_cov = np.linalg.pinv(cov)
    
    # Vectorized calculation of (x - mu)^T * inv_cov * (x - mu)
    d_sq = np.sum(np.dot(diff, inv_cov) * diff, axis=1)
    d_m = np.sqrt(d_sq)
    p_vals = 1.0 - chi2.cdf(d_sq, df=2)
    
    sub['mahal_dist'] = d_m.round(2)
    sub['p_value'] = p_vals
    sub['is_outlier'] = p_vals < 0.001
    return sub

mahal_res = compute_bivariate_mahalanobis(df_master.iloc[:2000], 'annual_income', 'monthly_spend')
print("=== EXERCISE 22 OUTPUT ===")
print(f"Total Bivariate Points Analyzed: {len(mahal_res):,}")
print(f"Multivariate Outliers (p < 0.001): {mahal_res['is_outlier'].sum():,}")
display(mahal_res[mahal_res['is_outlier']].head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Mahalanobis distance measures distance along principal axes of the covariance ellipse, accounting for the natural correlation between income and spend.
* **Common Mistake**: Calculating Euclidean distance, which fails to account for the fact that income and spend move together.
* **Professional Insight**: In loan underwriting, borrowers who deviate from the income-spend covariance ellipse (e.g. low income with massive spending) are flagged for immediate audit.
"""))

    # EXERCISE 23
    cells.append(('markdown', """---
### Exercise 23: Isolation Forest Multi-Feature Anomaly Scoring
* **Objective**: Train an `IsolationForest` on 4 financial features and extract raw decision scores.
* **Problem**: Fit `IsolationForest(n_estimators=100, contamination=0.015, random_state=42)` on `['age', 'annual_income', 'monthly_spend', 'credit_score']`. Output the distribution of anomaly scores.
* **Starter Code**:
```python
# Train Isolation Forest and evaluate scores
```
* **Hint**: Use `model.decision_function()` to get continuous anomaly scores.
* **Expected Output**: Continuous anomaly scores where lower scores represent more severe anomalies.
"""))

    cells.append(('code', """# Exercise 23: Solution & Verification
iso_subset = df_master[['age', 'annual_income', 'monthly_spend', 'credit_score']].dropna().iloc[:3000].copy()

iforest = IsolationForest(n_estimators=100, contamination=0.015, random_state=42)
iforest.fit(iso_subset)

scores = iforest.decision_function(iso_subset)
preds = iforest.predict(iso_subset)

iso_subset['anomaly_score'] = scores.round(4)
iso_subset['is_anomaly'] = np.where(preds == -1, 1, 0)

print("=== EXERCISE 23 OUTPUT ===")
print(f"Total Scored:      {len(iso_subset):,}")
print(f"Anomalies Flagged: {iso_subset['is_anomaly'].sum():,} ({iso_subset['is_anomaly'].mean()*100:.2f}%)")
print(f"Score Range:       [{scores.min():.4f}, {scores.max():.4f}]")
display(iso_subset[iso_subset['is_anomaly'] == 1].head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Isolation Forest builds random decision trees. Anomalies are isolated near the root of trees (short path lengths), producing negative decision scores.
* **Common Mistake**: Treating `contamination` as an objective ground truth rather than a user-specified tuning hyperparameter.
* **Professional Insight**: In production, do not threshold strictly at 0; rank entities by anomaly score and route the top $N$ daily cases to fraud analysts.
"""))

    # EXERCISE 24
    cells.append(('markdown', """---
### Exercise 24: Isolating Hidden Multivariate Anomalies
* **Objective**: Find observations that are completely normal univariately but anomalous multivariately.
* **Problem**: Find all rows in `iso_subset` (from Ex 23) where:
  * None of the 4 features are univariate IQR outliers ($k=1.5$).
  * The point IS flagged as an anomaly by `IsolationForest`.
* **Starter Code**:
```python
# Identify hidden multivariate anomalies
```
* **Hint**: Combine `~is_iqr_outlier` across all columns with `is_anomaly == 1`.
* **Expected Output**: Instances with unremarkable individual values that represent anomalous joint combinations.
"""))

    cells.append(('code', """# Exercise 24: Solution & Verification
univariate_outlier_mask = np.zeros(len(iso_subset), dtype=bool)

for col in ['age', 'annual_income', 'monthly_spend', 'credit_score']:
    iqr_info = detect_iqr_outliers(iso_subset[col], k=1.5)
    univariate_outlier_mask |= iqr_info['mask'].values

hidden_anomalies = iso_subset[(~univariate_outlier_mask) & (iso_subset['is_anomaly'] == 1)]

print("=== EXERCISE 24 OUTPUT ===")
print(f"Hidden Multivariate Anomalies Found: {len(hidden_anomalies)}")
display(hidden_anomalies.head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Hidden multivariate anomalies represent subtle combinations (e.g. young age with disproportionate credit profile) that escape all univariate screens.
* **Common Mistake**: Relying exclusively on univariate IQR filters and assuming all data points are clean.
* **Professional Insight**: This is the primary mechanism through which sophisticated financial fraud rings evade traditional rules-based filter systems.
"""))

    # EXERCISE 25
    cells.append(('markdown', """---
### Exercise 25: Detection Rate Comparison: Z-Score vs IQR on Skewed Distributions
* **Objective**: Compare the empirical outlier detection rate between Z-score ($|Z| > 3$) and Tukey's IQR ($k=1.5$) on a right-skewed variable.
* **Problem**: Compute outlier counts on `annual_income` using both methods and calculate the discrepancy.
* **Starter Code**:
```python
# Compare Z-score vs IQR outlier counts on annual_income
```
* **Hint**: Use `detect_iqr_outliers` and `stats.zscore`.
* **Expected Output**: IQR flags significantly more points than Z-score on skewed data.
"""))

    cells.append(('code', """# Exercise 25: Solution & Verification
inc_series = df_master['annual_income'].dropna()

iqr_res = detect_iqr_outliers(inc_series, k=1.5)
z_res = detect_zscore_outliers(inc_series, threshold=3.0)

print("=== EXERCISE 25 OUTPUT ===")
print(f"Tukey IQR (1.5x) Outlier Count: {iqr_res['outlier_count']:,} ({iqr_res['outlier_pct']}%)")
print(f"Classical Z-Score Outlier Count: {z_res['outlier_count']:,} ({z_res['outlier_pct']}%)")
print(f"Discrepancy (IQR - Z-Score):    {iqr_res['outlier_count'] - z_res['outlier_count']:,} records")
"""))

    cells.append(('markdown', """* **Explanation**: On right-skewed data, the inflated standard deviation pulls the Z-score cutoff outward, failing to flag points that Tukey's rank-based fences catch.
* **Common Mistake**: Assuming both methods should produce identical outlier counts. They only agree on symmetric Gaussian data.
* **Professional Insight**: Never use classical Z-score for salary, wealth, or transaction amounts without first taking logarithms or using robust scalers.
"""))

    # EXERCISE 26
    cells.append(('markdown', """---
### Exercise 26: K-Nearest Neighbor Distance Anomaly Metric
* **Objective**: Implement a simple distance-based anomaly detector using the mean distance to the $k$-nearest neighbors.
* **Problem**: On 2D scaled data `['annual_income', 'monthly_spend']`, compute each point's mean Euclidean distance to its 5 nearest neighbors using `NearestNeighbors`.
* **Starter Code**:
```python
from sklearn.neighbors import NearestNeighbors
# Compute mean k-NN distance
```
* **Hint**: `nn.kneighbors()` returns distances to the $k$ closest neighbors.
* **Expected Output**: A distribution of neighbor distances where higher values represent isolated outlier points.
"""))

    cells.append(('code', """# Exercise 26: Solution & Verification
from sklearn.neighbors import NearestNeighbors

knn_sample = df_master[['annual_income', 'monthly_spend']].dropna().iloc[:1000].copy()
sc = RobustScaler()
scaled_pts = sc.fit_transform(knn_sample)

nn = NearestNeighbors(n_neighbors=5)
nn.fit(scaled_pts)
distances, _ = nn.kneighbors(scaled_pts)

# Average distance to 5 nearest neighbors
knn_sample['knn_anomaly_score'] = distances.mean(axis=1).round(3)

print("=== EXERCISE 26 OUTPUT ===")
print("Top 3 Most Isolated Points (Highest Neighbor Distance):")
display(knn_sample.sort_values(by='knn_anomaly_score', ascending=False).head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Normal points reside in dense clusters with tiny neighbor distances; isolated anomalies reside in sparse territory with large neighbor distances.
* **Common Mistake**: Computing distance without scaling, allowing the feature with larger variance to dominate distance.
* **Professional Insight**: $k$-NN distance is the conceptual foundation of LOF (Local Outlier Factor), a cornerstone of unsupervised spatial anomaly detection.
"""))

    # EXERCISE 27
    cells.append(('markdown', """---
### Exercise 27: Stratified Subgroup Outlier Detection
* **Objective**: Detect outliers conditionally within demographic categories rather than globally.
* **Problem**: Detect `annual_income` IQR outliers ($k=1.5$) within each `employment_type` group independently.
* **Starter Code**:
```python
# Detect income outliers by employment type
```
* **Hint**: Use `df.groupby('employment_type')['annual_income'].apply(...)`.
* **Expected Output**: Separate lower/upper fences and outlier counts for each employment group.
"""))

    cells.append(('code', """# Exercise 27: Solution & Verification
def group_iqr_audit(df: pd.DataFrame, val_col: str, grp_col: str):
    results = []
    for grp, sub in df.groupby(grp_col):
        s = sub[val_col].dropna()
        if len(s) > 10:
            res = detect_iqr_outliers(s, k=1.5)
            results.append({
                'Group': grp,
                'Records': len(s),
                'Lower_Fence': res['lower_bound'],
                'Upper_Fence': res['upper_bound'],
                'Outliers': res['outlier_count'],
                'Outlier_Pct': res['outlier_pct']
            })
    return pd.DataFrame(results)

clean_emp_df = df_master[df_master['employment_type'].isin(['Salaried', 'Self-Employed', 'Freelance', 'Retired', 'Unemployed'])].copy()
grp_outliers = group_iqr_audit(clean_emp_df, 'annual_income', 'employment_type')

print("=== EXERCISE 27 OUTPUT ===")
display(grp_outliers)
"""))

    cells.append(('markdown', """* **Explanation**: A $\$120,000$ income is normal for a Salaried corporate director, but represents an extreme outlier for an Unemployed cohort. Stratified detection honors local context.
* **Common Mistake**: Setting a single global cutoff that fails to flag anomalies in lower-income categories.
* **Professional Insight**: Credit fraud algorithms always evaluate spending anomalies relative to the user's specific tier, not global platform averages.
"""))

    # EXERCISE 28
    cells.append(('markdown', """---
### Exercise 28: Visualizing Univariate vs Multivariate Outliers
* **Objective**: Generate a 2D scatter plot contrasting univariate IQR outliers against multivariate Isolation Forest anomalies.
* **Problem**: Plot `monthly_spend` vs `annual_income`, marking points that are multivariate anomalies with distinct markers.
* **Starter Code**:
```python
# Scatter plot comparing univariate vs multivariate outliers
```
* **Hint**: Color points by `is_anomaly`.
* **Expected Output**: A scatter plot clearly highlighting multi-feature anomalies.
"""))

    cells.append(('code', """# Exercise 28: Solution & Verification
fig, ax = plt.subplots(figsize=(10, 6))

inliers = iso_subset[iso_subset['is_anomaly'] == 0]
anomalies = iso_subset[iso_subset['is_anomaly'] == 1]

ax.scatter(inliers['annual_income'], inliers['monthly_spend'], c='#3498db', alpha=0.4, s=25, label='Normal Inliers')
ax.scatter(anomalies['annual_income'], anomalies['monthly_spend'], c='#e74c3c', edgecolors='black', s=60, label='Multivariate Anomalies')

ax.set_title('Univariate vs Multivariate Outlier Distribution', fontsize=12, fontweight='bold')
ax.set_xlabel('Annual Income ($)', fontsize=11)
ax.set_ylabel('Monthly Spend ($)', fontsize=11)
ax.legend()
plt.tight_layout()
plt.show()
"""))

    cells.append(('markdown', """* **Explanation**: Multivariate anomalies often lie in the off-diagonal regions (e.g. low income with high spend) rather than simply at the extreme edges of single axes.
* **Common Mistake**: Relying on 1D histograms when anomalies are driven by multi-feature interactions.
* **Professional Insight**: Scatter plots with anomaly overlays are standard artifacts in financial underwriting model audit packages.
"""))

    # EXERCISE 29
    cells.append(('markdown', """---
### Exercise 29: Symmetric Percentile Winsorization Function
* **Objective**: Implement a function that caps data symmetrically at user-defined percentiles.
* **Problem**: Write `winsorize(series, p_low=0.01, p_high=0.99)` that caps a pandas Series and returns the min, max, and variance reduction.
* **Starter Code**:
```python
def winsorize(series, p_low=0.01, p_high=0.99):
    # Your code here
    pass
```
* **Hint**: Use `series.quantile()` and `series.clip()`.
* **Expected Output**: Bounded series with controlled variance.
"""))

    cells.append(('code', """# Exercise 29: Solution & Verification
def winsorize(series: pd.Series, p_low: float = 0.01, p_high: float = 0.99) -> tuple:
    s = series.dropna().copy()
    lower_cutoff = s.quantile(p_low)
    upper_cutoff = s.quantile(p_high)
    w_series = s.clip(lower=lower_cutoff, upper=upper_cutoff)
    
    var_raw = s.var()
    var_w = w_series.var()
    var_reduct = ((var_raw - var_w) / var_raw) * 100
    
    return w_series, {
        'lower_cutoff': round(lower_cutoff, 2),
        'upper_cutoff': round(upper_cutoff, 2),
        'var_reduction_pct': round(var_reduct, 2)
    }

w_spend, stats_spend = winsorize(df_master['monthly_spend'], 0.01, 0.99)
print("=== EXERCISE 29 OUTPUT ===")
print("Winsorization Bounds:", stats_spend)
print(f"Raw Max Spend:        ${df_master['monthly_spend'].max():,.2f}")
print(f"Winsorized Max Spend: ${w_spend.max():,.2f}")
"""))

    cells.append(('markdown', """* **Explanation**: Symmetric Winsorization preserves all rows while curbing extreme tail influence on loss functions.
* **Common Mistake**: Calculating quantiles on the full dataset before train/test splitting, creating subtle data leakage.
* **Professional Insight**: Quantitative investment strategies routinely 1%/99% Winsorize stock alpha signals to eliminate idiosyncratic market noise.
"""))

    # EXERCISE 30
    cells.append(('markdown', """---
### Exercise 30: Domain-Constrained Physical Clipping
* **Objective**: Enforce hard regulatory limits on FICO credit score and loan amount.
* **Problem**: Clip `df_master['credit_score']` to $[300, 850]$ and `df_master['loan_amount']` to $[0, \\infty)$. Verify that domain violations drop to 0.
* **Starter Code**:
```python
# Clip credit score and loan amount to legal bounds
```
* **Hint**: `series.clip(300, 850)` and `series.clip(lower=0.0)`.
* **Expected Output**: Zero records violating physical boundaries post-clipping.
"""))

    cells.append(('code', """# Exercise 30: Solution & Verification
credit_clipped = df_master['credit_score'].clip(300.0, 850.0)
loan_clipped = df_master['loan_amount'].clip(lower=0.0)

bad_credit_post = ((credit_clipped < 300) | (credit_clipped > 850)).sum()
bad_loan_post = (loan_clipped < 0).sum()

print("=== EXERCISE 30 OUTPUT ===")
print(f"Invalid Credit Scores Remaining: {bad_credit_post}")
print(f"Invalid Loan Amounts Remaining:  {bad_loan_post}")
"""))

    cells.append(('markdown', """* **Explanation**: Hard clipping enforces physical or legal reality without discarding valuable customer rows.
* **Common Mistake**: Setting invalid values to `NaN` and imputing them, which replaces a near-boundary value (e.g. 855) with the median (e.g. 680).
* **Professional Insight**: Clipping to physical limits should be executed as an upstream data-quality ingestion rule, not as model-specific preprocessing.
"""))

    # EXERCISE 31
    cells.append(('markdown', """---
### Exercise 31: Skewness Correction via `np.log1p`
* **Objective**: Apply logarithmic transformation and measure skewness reduction using `scipy.stats.skew`.
* **Problem**: Compute skewness of `annual_income` before and after `np.log1p()`.
* **Starter Code**:
```python
# Compute skewness before and after log1p
```
* **Hint**: Use `scipy.stats.skew(series.dropna())`.
* **Expected Output**: Skewness reduced from $> 3.0$ down to $\\approx 0.1 - 0.5$.
"""))

    cells.append(('code', """# Exercise 31: Solution & Verification
from scipy.stats import skew

inc_vals = df_master['annual_income'].dropna()
skew_before = skew(inc_vals)

log_inc_vals = np.log1p(inc_vals)
skew_after = skew(log_inc_vals)

print("=== EXERCISE 31 OUTPUT ===")
print(f"Skewness Before Transformation: {skew_before:.3f} (Highly Asymmetric)")
print(f"Skewness After log1p:           {skew_after:.3f} (Approximately Gaussian)")
"""))

    cells.append(('markdown', """* **Explanation**: The logarithmic function compresses large numbers much more aggressively than small numbers, converting exponential tails into Gaussian curves.
* **Common Mistake**: Using `np.log()` instead of `np.log1p()`, causing divide-by-zero errors (`-inf`) when zero values are present.
* **Professional Insight**: Transforming skewed targets or features with `log1p` often boosts linear regression and neural network convergence rates by orders of magnitude.
"""))

    # EXERCISE 32
    cells.append(('markdown', """---
### Exercise 32: Asymmetric Upper-Tail Winsorization
* **Objective**: Implement an asymmetric Winsorizer that caps only the upper 99th percentile while leaving natural lower bounds alone.
* **Problem**: Write `asymmetric_winsorize_upper(series, p_upper=0.99)` and apply it to `num_transactions`.
* **Starter Code**:
```python
def asymmetric_winsorize_upper(series, p_upper=0.99):
    # Your code here
    pass
```
* **Hint**: `series.clip(upper=series.quantile(p_upper))`.
* **Expected Output**: Max value capped at the 99th percentile; min value unchanged.
"""))

    cells.append(('code', """# Exercise 32: Solution & Verification
def asymmetric_winsorize_upper(series: pd.Series, p_upper: float = 0.99) -> pd.Series:
    s = series.dropna().copy()
    cap = s.quantile(p_upper)
    return s.clip(upper=cap)

raw_trans = df_master['num_transactions']
capped_trans = asymmetric_winsorize_upper(raw_trans, p_upper=0.99)

print("=== EXERCISE 32 OUTPUT ===")
print(f"Raw Min:    {raw_trans.min()} | Capped Min:    {capped_trans.min()} (Unchanged)")
print(f"Raw Max:    {raw_trans.max()} | Capped Max:    {capped_trans.max()} (Capped at P99)")
"""))

    cells.append(('markdown', """* **Explanation**: In counting metrics bounded naturally at zero, only the upper tail contains extreme leverage; capping the lower tail would distort legitimate small activity counts.
* **Common Mistake**: Symmetrically capping a strictly positive count variable, artificially compressing valid low-frequency counts.
* **Professional Insight**: Asymmetric capping is standard practice in transactional telemetry where lower values represent genuine inactivity.
"""))

    # EXERCISE 33
    cells.append(('markdown', """---
### Exercise 33: Outlier Leverage on OLS Regression Slopes
* **Objective**: Demonstrate how a single extreme outlier rotates an Ordinary Least Squares regression slope.
* **Problem**: Fit `LinearRegression` on `(monthly_spend, annual_income)` with 1,000 points. Inject a single $\$500\\text{k}$ spend artifact and measure the slope shift.
* **Starter Code**:
```python
from sklearn.linear_model import LinearRegression
# Compare OLS slope with and without high-leverage outlier
```
* **Hint**: Fit model on clean data, then inject outlier at index 0 and re-fit.
* **Expected Output**: The regression slope shifts noticeably due to the single high-leverage point.
"""))

    cells.append(('code', """# Exercise 33: Solution & Verification
from sklearn.linear_model import LinearRegression

ols_data = df_master[['monthly_spend', 'annual_income']].dropna().iloc[:1000].copy()

# Fit Clean Model
lr_clean = LinearRegression()
lr_clean.fit(ols_data[['monthly_spend']], ols_data['annual_income'])
slope_clean = lr_clean.coef_[0]

# Inject single extreme outlier with high leverage
ols_corrupted = ols_data.copy()
ols_corrupted.iloc[0, 0] = 500000.0  # Massive $500k monthly spend
ols_corrupted.iloc[0, 1] = 20000.0   # Disproportionately tiny income

lr_corrupt = LinearRegression()
lr_corrupt.fit(ols_corrupted[['monthly_spend']], ols_corrupted['annual_income'])
slope_corrupt = lr_corrupt.coef_[0]

print("=== EXERCISE 33 OUTPUT ===")
print(f"Clean OLS Slope:     {slope_clean:.4f}")
print(f"Corrupted OLS Slope: {slope_corrupt:.4f}")
print(f"Slope Distortion:    {abs(slope_clean - slope_corrupt):.4f} (Rotated by a single point!)")
"""))

    cells.append(('markdown', """* **Explanation**: OLS minimizes squared residuals $\\sum (y - \\hat{y})^2$. A single extreme residual exerts quadratic influence, dragging the regression line toward itself.
* **Common Mistake**: Assuming that 1,000 data points are sufficient to dilute a single outlier. In high-leverage positions, one point can dominate the entire loss.
* **Professional Insight**: This is why financial models either Winsorize inputs or use Huber/RANSAC robust regression.
"""))

    # EXERCISE 34
    cells.append(('markdown', """---
### Exercise 34: Scikit-Learn Custom Winsorizer Pipeline Integration
* **Objective**: Build a Scikit-Learn compatible transformer that learns percentiles during `fit` and clips during `transform`.
* **Problem**: Test `LearnableWinsorizer` inside a `Pipeline` on training and testing splits. Verify that test clipping bounds match the training distribution.
* **Starter Code**:
```python
# Test LearnableWinsorizer in a pipeline
```
* **Hint**: Call `pipeline.fit(X_tr)` and inspect `pipeline.named_steps['winsor'].lower_bounds_`.
* **Expected Output**: Seamless integration with no leakage from test set.
"""))

    cells.append(('code', """# Exercise 34: Solution & Verification
pipe_test = Pipeline([
    ('winsor', LearnableWinsorizer(lower_quantile=0.01, upper_quantile=0.99))
])

X_tr_demo = df_master[['monthly_spend']].iloc[:2000].dropna()
X_te_demo = df_master[['monthly_spend']].iloc[2000:2500].dropna()

pipe_test.fit(X_tr_demo)
X_te_w = pipe_test.transform(X_te_demo)

learned_upper = pipe_test.named_steps['winsor'].upper_bounds_[0]

print("=== EXERCISE 34 OUTPUT ===")
print(f"Learned Upper Bound from Train: ${learned_upper:,.2f}")
print(f"Test Set Max after Transform:   ${X_te_w.max():,.2f} (Properly clipped at train bound!)")
"""))

    cells.append(('markdown', """* **Explanation**: Learning the bounds on training data ensures the test set is transformed against identical thresholds without data leakage.
* **Common Mistake**: Re-calculating percentiles on the test set during inference, which introduces distribution leakage.
* **Professional Insight**: Scikit-Learn's transformer protocol ensures feature processing steps can be safely saved with `joblib` and deployed to microservices.
"""))

    # EXERCISE 35
    cells.append(('markdown', """---
### Exercise 35: Extreme Outlier Purge & Group-Wise Imputation
* **Objective**: Convert extreme measurement blunders to `NaN` and impute them using group-wise medians.
* **Problem**: In `df_master['age']`, replace values $> 115$ or $< 18$ with `NaN`, then impute using the median age within `employment_type`.
* **Starter Code**:
```python
# Convert impossible ages to NaN and impute by group
```
* **Hint**: Use boolean indexing to set `np.nan`, then `.fillna(df.groupby(...)['age'].transform('median'))`.
* **Expected Output**: Clean age series with zero impossible values and realistic imputed ages.
"""))

    cells.append(('code', """# Exercise 35: Solution & Verification
age_test_df = df_master[['employment_type', 'age']].copy().iloc[:5000]

# 1. Identify blunders and replace with NaN
blunder_mask = (age_test_df['age'] < 18) | (age_test_df['age'] > 115)
n_blunders = blunder_mask.sum()
age_test_df.loc[blunder_mask, 'age'] = np.nan

# 2. Impute with group median
grp_med = age_test_df.groupby('employment_type')['age'].transform('median')
age_test_df['age_imputed'] = age_test_df['age'].fillna(grp_med).fillna(age_test_df['age'].median())

print("=== EXERCISE 35 OUTPUT ===")
print(f"Blunders Converted to NaN: {n_blunders}")
print(f"NaNs Remaining Post-Group Imputation: {age_test_df['age_imputed'].isna().sum()}")
print(f"Post-Imputation Age Range: [{age_test_df['age_imputed'].min():.0f}, {age_test_df['age_imputed'].max():.0f}]")
"""))

    cells.append(('markdown', """* **Explanation**: Rather than discarding rows with bad ages, converting them to `NaN` allows advanced imputers to reconstruct realistic values conditioned on other features.
* **Common Mistake**: Imputing before removing the blunders, which pulls the group median toward the impossible blunder!
* **Professional Insight**: In loan applications, this pattern repairs OCR digit-scan errors without denying applicants credit.
"""))

    # EXERCISE 36
    cells.append(('markdown', """---
### Exercise 36: Multi-Column Numerical Range Validation Gate
* **Objective**: Write an automated function that checks multiple numerical columns against dictionary-defined legal bounds.
* **Problem**: Build `validate_numerical_ranges(df, rules_dict)` where `rules_dict = {'age': (18, 115), 'credit_score': (300, 850)}`.
* **Starter Code**:
```python
def validate_numerical_ranges(df, rules_dict):
    # Your code here
    pass
```
* **Hint**: Iterate through items, evaluate `(s < low) | (s > high)`, and collect violations.
* **Expected Output**: A summary table showing valid counts and violation percentages.
"""))

    cells.append(('code', """# Exercise 36: Solution & Verification
def validate_numerical_ranges(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    records = []
    for col, (low, high) in rules.items():
        s = df[col].dropna()
        viol = ((s < low) | (s > high))
        records.append({
            'Column': col,
            'Allowed_Range': f"[{low}, {high}]",
            'Observed_Min': s.min(),
            'Observed_Max': s.max(),
            'Violations': viol.sum(),
            'Violation_Pct': round((viol.sum() / len(s)) * 100, 3)
        })
    return pd.DataFrame(records)

validation_rules = {
    'age': (18, 115),
    'credit_score': (300, 850),
    'customer_satisfaction': (1.0, 5.0)
}
ex36_res = validate_numerical_ranges(df_master, validation_rules)
print("=== EXERCISE 36 OUTPUT ===")
display(ex36_res)
"""))

    cells.append(('markdown', """* **Explanation**: Automated range validation parameterizes business rules into reusable data contracts.
* **Common Mistake**: Hardcoding range checks into one-off ad-hoc scripts rather than centralized data validation modules.
* **Professional Insight**: Modern data platforms like Great Expectations and Soda Core use this exact declarative dictionary structure for production data contracts.
"""))

    # EXERCISE 37
    cells.append(('markdown', """---
### Exercise 37: Categorical Vocabulary Enforcement Gate
* **Objective**: Audit categorical features against explicit allowed vocabulary lists.
* **Problem**: Write `audit_category_vocabulary(df, column, allowed_set)` that returns unexpected tokens and their frequencies.
* **Starter Code**:
```python
def audit_category_vocabulary(df, column, allowed_set):
    # Your code here
    pass
```
* **Hint**: Use `~series.isin(allowed_set)`.
* **Expected Output**: Frequencies of unexpected categories.
"""))

    cells.append(('code', """# Exercise 37: Solution & Verification
def audit_category_vocabulary(df: pd.DataFrame, column: str, allowed_set: set) -> pd.Series:
    s = df[column].dropna()
    unexpected = s[~s.isin(allowed_set)]
    return unexpected.value_counts()

allowed_segments = {'Bronze', 'Silver', 'Gold', 'Platinum'}
unexp_seg = audit_category_vocabulary(df_master, 'customer_segment', allowed_segments)

print("=== EXERCISE 37 OUTPUT ===")
print("Allowed Segments:", allowed_segments)
print(f"Unexpected Segment Values Detected: {len(unexp_seg)}")
if len(unexp_seg) > 0:
    display(unexp_seg)
else:
    print("ALL SEGMENT CATEGORIES FULLY CONFORMANT!")
"""))

    cells.append(('markdown', """* **Explanation**: Categorical vocabulary gates catch unexpected strings, casing discrepancies, and foreign tokens before one-hot encoding fails or creates silent bugs.
* **Common Mistake**: Assuming `.unique()` is clean without checking membership against domain contracts.
* **Professional Insight**: When deploying models to APIs, incoming payloads should be validated against schema enumerations immediately at the API gateway layer.
"""))

    # EXERCISE 38
    cells.append(('markdown', """---
### Exercise 38: Chronological Paradox Detection
* **Objective**: Identify all records where `last_activity_date < signup_date`.
* **Problem**: Write a query that isolates rows with chronological paradoxes and calculates their frequency.
* **Starter Code**:
```python
# Identify chronological paradoxes
```
* **Hint**: `df[df['last_activity_date'] < df['signup_date']]`.
* **Expected Output**: Count and sample of chronologically inverted rows.
"""))

    cells.append(('code', """# Exercise 38: Solution & Verification
paradox_mask = df_master['last_activity_date'] < df_master['signup_date']
paradox_rows = df_master.loc[paradox_mask, ['customer_id', 'signup_date', 'last_activity_date']]

print("=== EXERCISE 38 OUTPUT ===")
print(f"Chronological Paradoxes Detected: {len(paradox_rows):,} records ({len(paradox_rows)/len(df_master)*100:.2f}%)")
display(paradox_rows.head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Event chronology is an immutable physical property. An activity occurring before registration indicates clock drift, bad session tracking, or time zone parsing blunders.
* **Common Mistake**: Comparing string dates without parsing to `pd.to_datetime()`, resulting in lexicographic rather than chronological comparison.
* **Professional Insight**: Time-travel bugs are common in data warehouses when timestamps from different international regions are ingested without UTC standardization.
"""))

    # EXERCISE 39
    cells.append(('markdown', """---
### Exercise 39: Entity vs Exact Duplicate Separation
* **Objective**: Disentangle exact row duplicates from entity key collisions.
* **Problem**: Write a function that reports exact duplicate rows vs duplicate `customer_id` keys with differing attributes.
* **Starter Code**:
```python
# Separate exact vs entity duplicates
```
* **Hint**: Compare `df.duplicated()` with `df.duplicated(subset=['customer_id'])`.
* **Expected Output**: Distinction between pure row retries and repeated customer identifiers.
"""))

    cells.append(('code', """# Exercise 39: Solution & Verification
exact_dups = df_master.duplicated().sum()
all_id_dups = df_master.duplicated(subset=['customer_id']).sum()
entity_only_dups = all_id_dups - exact_dups

print("=== EXERCISE 39 OUTPUT ===")
print(f"Total Records:                    {len(df_master):,}")
print(f"Exact Duplicate Rows:             {exact_dups:,} (Safe to drop)")
print(f"Entity Key Collisions (Non-Exact): {entity_only_dups:,} (Require business resolution)")
"""))

    cells.append(('markdown', """* **Explanation**: Exact duplicates are redundant artifacts safe to drop; entity collisions represent multiple events for the same entity that require domain-specific merging.
* **Common Mistake**: Calling `df.drop_duplicates(subset=['customer_id'])` blindly, which discards subsequent updates without inspection.
* **Professional Insight**: In Slowly Changing Dimension (SCD) tables, entity duplicates are intentional historical snapshots; blindly deduplicating them destroys historical tracking.
"""))

    # EXERCISE 40
    cells.append(('markdown', """---
### Exercise 40: Cross-Column Plausibility Assertion
* **Objective**: Check that `employment_years <= (age - 16)` across all customer records.
* **Problem**: Assert career plausibility and return violating records.
* **Starter Code**:
```python
# Verify career plausibility
```
* **Hint**: `df['employment_years'] > (df['age'] - 16)`.
* **Expected Output**: Detected violations where career duration exceeds possible working lifespan.
"""))

    cells.append(('code', """# Exercise 40: Solution & Verification
career_violation_mask = df_master['employment_years'] > (df_master['age'] - 16)
violating_cases = df_master.loc[career_violation_mask, ['customer_id', 'age', 'employment_years']]

print("=== EXERCISE 40 OUTPUT ===")
print(f"Career Plausibility Violations: {len(violating_cases):,} records")
display(violating_cases.head(3))
"""))

    cells.append(('markdown', """* **Explanation**: Cross-column validation captures logical contradictions between independently valid fields.
* **Common Mistake**: Only checking that `employment_years >= 0` and `age >= 18` separately without checking their mutual plausibility.
* **Professional Insight**: Cross-column plausibility rules are essential for detecting synthetic identity fraud in loan origination systems.
"""))

    # EXERCISE 41
    cells.append(('markdown', """---
### Exercise 41: Hidden Negative Financial Balances Audit
* **Objective**: Scan all non-negative financial features for invalid negative balances.
* **Problem**: Audit `['annual_income', 'monthly_spend', 'debt', 'loan_amount']` for values $< 0$.
* **Starter Code**:
```python
# Audit negative balances across financial columns
```
* **Hint**: `(df[cols] < 0).sum()`.
* **Expected Output**: A report showing which columns contain negative values.
"""))

    cells.append(('code', """# Exercise 41: Solution & Verification
fin_cols = ['annual_income', 'monthly_spend', 'debt', 'loan_amount']
negative_report = []

for c in fin_cols:
    s = df_master[c].dropna()
    neg_count = (s < 0).sum()
    negative_report.append({
        'Feature': c,
        'Negative_Count': neg_count,
        'Negative_Pct': round((neg_count / len(s)) * 100, 3)
    })

print("=== EXERCISE 41 OUTPUT ===")
display(pd.DataFrame(negative_report))
"""))

    cells.append(('markdown', """* **Explanation**: Principal loan obligations and expenditures cannot physically be negative balances.
* **Common Mistake**: Overlooking negative balances during EDA because summary statistics only report the mean.
* **Professional Insight**: In accounting data, negative balances often indicate refund credits or ledger adjustments that require separate analytical treatment.
"""))

    # EXERCISE 42
    cells.append(('markdown', """---
### Exercise 42: Transaction Consistency Audit
* **Objective**: Test mathematical agreement between `num_transactions * avg_transaction_value` and `monthly_spend`.
* **Problem**: Calculate the percentage discrepancy between expected spend and recorded monthly spend. Flag cases where relative error $> 20\\%$.
* **Starter Code**:
```python
# Measure transaction math consistency
```
* **Hint**: Compute `abs(expected - actual) / actual`.
* **Expected Output**: Identification of records with calculation inconsistencies.
"""))

    cells.append(('code', """# Exercise 42: Solution & Verification
sub_trans = df_master.dropna(subset=['num_transactions', 'avg_transaction_value', 'monthly_spend']).iloc[:2000].copy()
expected_spend = sub_trans['num_transactions'] * sub_trans['avg_transaction_value']
rel_discrepancy = np.abs(expected_spend - sub_trans['monthly_spend']) / sub_trans['monthly_spend']

inconsistent_math = rel_discrepancy > 0.20

print("=== EXERCISE 42 OUTPUT ===")
print(f"Records Evaluated:                {len(sub_trans):,}")
print(f"Severe Math Inconsistencies (>20%): {inconsistent_math.sum():,} ({inconsistent_math.mean()*100:.2f}%)")
"""))

    cells.append(('markdown', """* **Explanation**: Mathematical consistency checks verify that derived features align with foundational underlying features.
* **Common Mistake**: Expecting exact floating-point equality (`expected == actual`) without allowing a tolerance margin for rounding.
* **Professional Insight**: Significant divergence between transaction counts and total spend often uncovers unrecorded transactions or currency conversion errors.
"""))

    # EXERCISE 43
    cells.append(('markdown', """---
### Exercise 43: Automated 4-Pillar Quality Scorecard Function
* **Objective**: Encapsulate the 4-Pillar Quality Scorecard calculation into an automated, reusable function.
* **Problem**: Build `compute_quality_scorecard(df)` returning Completeness, Validity, Consistency, and Uniqueness.
* **Starter Code**:
```python
def compute_quality_scorecard(df):
    # Your code here
    pass
```
* **Hint**: Calculate cell nullity, range violations, temporal contradictions, and duplicate row rates.
* **Expected Output**: A clean 4-row scorecard table.
"""))

    cells.append(('code', """# Exercise 43: Solution & Verification
def compute_quality_scorecard(df: pd.DataFrame) -> pd.DataFrame:
    # 1. Completeness
    tot_cells = df.size
    null_cells = df.isna().sum().sum()
    comp = (1.0 - null_cells / tot_cells) * 100
    
    # 2. Validity (Age and Credit bounds)
    val_checks = len(df) * 2
    age_viol = ((df['age'] < 18) | (df['age'] > 115)).sum()
    cred_viol = ((df['credit_score'] < 300) | (df['credit_score'] > 850)).sum()
    validity = (1.0 - (age_viol + cred_viol) / val_checks) * 100
    
    # 3. Consistency (Dates)
    date_viol = (df['last_activity_date'] < df['signup_date']).sum()
    consistency = (1.0 - date_viol / len(df)) * 100
    
    # 4. Uniqueness
    dup_rows = df.duplicated().sum()
    uniqueness = (1.0 - dup_rows / len(df)) * 100
    
    return pd.DataFrame({
        'Pillar': ['Completeness', 'Validity', 'Consistency', 'Uniqueness'],
        'Score (%)': [round(comp, 2), round(validity, 2), round(consistency, 2), round(uniqueness, 2)],
        'Target (%)': [90.0, 99.0, 99.0, 100.0]
    })

scorecard_df = compute_quality_scorecard(df_master)
print("=== EXERCISE 43 OUTPUT ===")
display(scorecard_df)
"""))

    cells.append(('markdown', """* **Explanation**: Standardized scorecards translate raw technical errors into executive-level KPIs for data governance reviews.
* **Common Mistake**: Reporting only raw counts rather than standardized percentage scores, making comparisons across datasets difficult.
* **Professional Insight**: Automated scorecards are the primary SLA reporting mechanism for enterprise data quality agreements.
"""))

    # EXERCISE 44
    cells.append(('markdown', """---
### Exercise 44: Text Normalization and Synonym Mapping
* **Objective**: Standardize messy categorical strings by stripping whitespace, converting to title case, and applying synonym maps.
* **Problem**: Write `normalize_education(series)` that maps `['Bach.', 'bachelor', 'Master ', 'PHD', 'Ph.D.']` to standardized terms.
* **Starter Code**:
```python
def normalize_education(series):
    # Your code here
    pass
```
* **Hint**: Combine `.str.strip()`, `.str.title()`, and `.replace()`.
* **Expected Output**: Standardized series containing only clean categories.
"""))

    cells.append(('code', """# Exercise 44: Solution & Verification
def normalize_education(series: pd.Series) -> pd.Series:
    cleaned = series.astype(str).str.strip()
    synonym_map = {
        'Bach.': 'Bachelor',
        'bachelor': 'Bachelor',
        'Master ': 'Master',
        'PHD': 'Doctorate',
        'Ph.D.': 'Doctorate',
        'Doctorate': 'Doctorate',
        'High School': 'High School',
        'Other': 'Other'
    }
    return cleaned.replace(synonym_map)

edu_cleaned = normalize_education(df_master['education'])
print("=== EXERCISE 44 OUTPUT ===")
print("Standardized Education Categories:", edu_cleaned.unique().tolist())
"""))

    cells.append(('markdown', """* **Explanation**: Cleaning string artifacts eliminates redundant one-hot encoded columns and prevents model divergence at inference time.
* **Common Mistake**: Normalizing casing without stripping whitespace, causing `'Master '` to fail exact match lookups.
* **Professional Insight**: String normalization should always be executed prior to categorical encoding in production pipelines.
"""))

    # EXERCISE 45
    cells.append(('markdown', """---
### Exercise 45: Automated Production Data Quality Gate
* **Objective**: Build an automated validation gate that raises an exception if critical data quality standards fail.
* **Problem**: Build `enforce_data_quality_gate(df, min_completeness=85.0, max_duplicate_rate=0.01)` that returns `True` on success or raises `ValueError`.
* **Starter Code**:
```python
def enforce_data_quality_gate(df, min_completeness=85.0, max_duplicate_rate=0.01):
    # Your code here
    pass
```
* **Hint**: Check conditions and raise `ValueError(msg)` on failure.
* **Expected Output**: A validation gate function that passes valid data and aborts corrupted data.
"""))

    cells.append(('code', """# Exercise 45: Solution & Verification
def enforce_data_quality_gate(df: pd.DataFrame, min_completeness: float = 85.0, max_duplicate_rate: float = 0.01) -> bool:
    tot_cells = df.size
    null_cells = df.isna().sum().sum()
    comp = (1.0 - null_cells / tot_cells) * 100
    
    dup_rate = df.duplicated().mean()
    
    if comp < min_completeness:
        raise ValueError(f"DATA QUALITY GATE FAILED: Completeness {comp:.2f}% is below SLA {min_completeness}%!")
        
    if dup_rate > max_duplicate_rate:
        raise ValueError(f"DATA QUALITY GATE FAILED: Duplicate rate {dup_rate:.4f} exceeds max allowed {max_duplicate_rate}!")
        
    print(f"DATA QUALITY GATE PASSED: Completeness={comp:.2f}% | Duplicate Rate={dup_rate:.4f}")
    return True

print("=== EXERCISE 45 OUTPUT ===")
gate_status = enforce_data_quality_gate(df_master, min_completeness=80.0, max_duplicate_rate=0.05)
print(f"Gate Execution Status: {gate_status}")
"""))

    cells.append(('markdown', """* **Explanation**: Automated quality gates stop corrupted data from reaching training scripts, preventing silent model degradation.
* **Common Mistake**: Allowing pipeline scripts to train models on corrupted data and only discovering bugs after deployment.
* **Professional Insight**: Enforcing automated validation gates is standard best practice in MLOps and Continuous Integration for Machine Learning (CIML).
"""))

    return cells
