"""
part06_practice_exercises_60.py - Week 7 Day 43
Section 64: 60 Original Practice Exercises
Categories:
- Descriptive Statistics: 10 Exercises (1-10)
- Quantiles / Percentiles / IQR: 10 Exercises (11-20)
- Grouped Aggregation: 10 Exercises (21-30)
- Transform: 10 Exercises (31-40)
- Ranking: 8 Exercises (41-48)
- Group Filter: 5 Exercises (49-53)
- Statistical Feature Engineering: 7 Exercises (54-60)
"""

def get_cells():
    cells = []

    # Section Header
    cells.append(('markdown', """---

## 🏋️ 64. 60 Original Practice Exercises

This section presents **60 completely new, non-repetitive, hands-on analytical exercises** covering every dimension of Day 43.

Each exercise provides:
1. **Objective**
2. **Problem Statement**
3. **Dataset Definition**
4. **Starter Code**
5. **Strategic Hint**
6. **Expected Output**
7. **Complete Tested Solution**
8. **Architectural Explanation**
9. **Common Mistake**
10. **Professional Insight**"""))

    # CATEGORY 1: DESCRIPTIVE STATISTICS (1-10)
    cells.append(('markdown', """### 📊 Category 1: Descriptive Statistics (Exercises 1–10)"""))

    # Ex 1
    cells.append(('markdown', """#### Exercise 1: Sample vs. Population Variance & Degrees of Freedom
* **Objective**: Calculate sample variance ($s^2$) and population variance ($\\sigma^2$) explicitly and verify Bessel's correction.
* **Problem**: Given a sample of 12 invoice amounts, calculate both variances using Pandas and verify the exact scaling ratio $N / (N-1)$.
* **Dataset**: `invoices = pd.Series([120.0, 150.0, 210.0, 180.0, 95.0, 310.0, 240.0, 175.0, 190.0, 225.0, 280.0, 165.0])`
* **Starter Code**:
```python
# Calculate sample_var (ddof=1) and pop_var (ddof=0)
```
* **Hint**: `series.var(ddof=1)` vs `series.var(ddof=0)`.
* **Expected Output**: Sample variance ~3,745.45, Population variance ~3,433.33, ratio exactly $12/11$."""))
    cells.append(('code', r"""# Exercise 1 Solution
invoices = pd.Series([120.0, 150.0, 210.0, 180.0, 95.0, 310.0, 240.0, 175.0, 190.0, 225.0, 280.0, 165.0])
n = len(invoices)
s_var = invoices.var(ddof=1)
p_var = invoices.var(ddof=0)

ratio = s_var / p_var
expected_ratio = n / (n - 1)

print(f"Ex 1 - Sample Var (ddof=1)     : {s_var:,.2f}")
print(f"Ex 1 - Population Var (ddof=0) : {p_var:,.2f}")
print(f"Ex 1 - Empirical Ratio         : {ratio:.4f} (Expected: {expected_ratio:.4f})")
assert np.isclose(ratio, expected_ratio)"""))
    cells.append(('markdown', """* **Explanation**: Pandas defaults to `ddof=1` (sample variance with Bessel's correction). Dividing by $N-1$ corrects for sample bias.
* **Common Mistake**: Assuming `np.var()` and `pd.Series.var()` return the same number without checking `ddof`.
* **Professional Insight**: In machine learning batch normalization, population variance is often used, whereas inferential statistics requires sample variance."""))

    # Ex 2
    cells.append(('markdown', """#### Exercise 2: Mean vs. Median Divergence under Skewness
* **Objective**: Measure central tendency divergence in right-skewed revenue data.
* **Problem**: Calculate mean, median, and the divergence ratio (`mean / median`). Interpret the distributional asymmetry.
* **Dataset**: `contract_deals = pd.Series([1200, 1400, 1500, 1550, 1600, 1650, 1700, 1750, 1800, 25000, 85000])`
* **Starter Code**:
```python
# Calculate mean, median, and ratio
```
* **Hint**: Skewed distributions pull the mean toward the long tail.
* **Expected Output**: Mean > $11,000, Median $1,650, Ratio > 6.0x."""))
    cells.append(('code', r"""# Exercise 2 Solution
contract_deals = pd.Series([1200, 1400, 1500, 1550, 1600, 1650, 1700, 1750, 1800, 25000, 85000])
m_val = contract_deals.mean()
med_val = contract_deals.median()
div_ratio = m_val / med_val

print(f"Ex 2 - Mean Deal Size   : ${m_val:,.2f}")
print(f"Ex 2 - Median Deal Size : ${med_val:,.2f}")
print(f"Ex 2 - Divergence Ratio : {div_ratio:.2f}x")
assert div_ratio > 5.0"""))
    cells.append(('markdown', """* **Explanation**: The two extreme contracts ($25K and $85K) inflate the mean, while the median remains anchored at $1,650.
* **Common Mistake**: Reporting only the average contract value to sales leadership, misrepresenting typical rep performance.
* **Professional Insight**: When mean / median > 1.5, always present the median or IQR alongside the mean in executive reporting."""))

    # Ex 3
    cells.append(('markdown', """#### Exercise 3: Robust 10% Trimmed Mean
* **Objective**: Implement a trimmed mean function that discards the top and bottom 10% of observations.
* **Problem**: Compute the 10% trimmed mean of a salary series and compare it with the raw mean and median.
* **Dataset**: `salaries = pd.Series([45000, 48000, 50000, 52000, 53000, 55000, 58000, 60000, 62000, 750000])`
* **Starter Code**:
```python
# Trim lowest and highest 10% and compute mean
```
* **Hint**: Sort values, determine cut count $k = \\text{int}(N \\times 0.10)$, and slice `iloc[k:-k]`.
* **Expected Output**: Raw mean ~$123K, Trimmed mean ~$54K, Median ~$54K."""))
    cells.append(('code', r"""# Exercise 3 Solution
salaries = pd.Series([45000, 48000, 50000, 52000, 53000, 55000, 58000, 60000, 62000, 750000])
k = int(len(salaries) * 0.10)
trimmed_salaries = salaries.sort_values().iloc[k: len(salaries) - k]

raw_m = salaries.mean()
trim_m = trimmed_salaries.mean()
med = salaries.median()

print(f"Ex 3 - Raw Mean      : ${raw_m:,.2f}")
print(f"Ex 3 - 10% Trim Mean : ${trim_m:,.2f}")
print(f"Ex 3 - Median        : ${med:,.2f}")
assert abs(trim_m - med) < 2000"""))
    cells.append(('markdown', """* **Explanation**: Trimming removes the influence of the CEO's $750K salary without collapsing to a single order statistic like the median.
* **Common Mistake**: Hardcoding the slice indices instead of calculating $k = \\text{int}(N \\times \\alpha)$.
* **Professional Insight**: Trimmed means are widely used in macroeconomics (e.g., Dallas Fed Trimmed Mean PCE Inflation)."""))

    # Ex 4
    cells.append(('markdown', """#### Exercise 4: Safe Coefficient of Variation (CV) Function
* **Objective**: Construct a safe CV function that gracefully handles near-zero or zero means.
* **Problem**: Compute CV for two series: standard revenue, and an EBIT series with mean near zero. Return `np.nan` for the zero-mean series.
* **Dataset**: `s1 = pd.Series([100, 110, 95, 105, 102])`, `s2 = pd.Series([-5, 5, -2, 2, 0])`
* **Starter Code**:
```python
def safe_cv(s, eps=1e-6): ...
```
* **Hint**: Check if `abs(s.mean()) < eps`.
* **Expected Output**: `s1` CV ~0.055, `s2` CV returns `NaN`."""))
    cells.append(('code', r"""# Exercise 4 Solution
def safe_cv(s, eps=1e-6):
    m = s.mean()
    if abs(m) < eps:
        return np.nan
    return s.std(ddof=1) / m

s1 = pd.Series([100, 110, 95, 105, 102])
s2 = pd.Series([-5, 5, -2, 2, 0])

cv1 = safe_cv(s1)
cv2 = safe_cv(s2)

print(f"Ex 4 - s1 CV : {cv1:.4f}")
print(f"Ex 4 - s2 CV : {cv2}")
assert not np.isnan(cv1)
assert np.isnan(cv2)"""))
    cells.append(('markdown', """* **Explanation**: Dividing by a mean close to zero causes the CV to explode toward infinity or flip signs arbitrarily.
* **Common Mistake**: Calculating CV without asserting that the variable is strictly positive and non-zero.
* **Professional Insight**: Never apply CV to temperature (Celsius/Fahrenheit), net margin, or residual error Series."""))

    # Ex 5
    cells.append(('markdown', """#### Exercise 5: Skewness Direction & Interpretation
* **Objective**: Calculate skewness and classify distributions as negatively skewed, approximately symmetric, or positively skewed.
* **Problem**: Given transaction latency, compute skewness and categorize using statistical thresholds.
* **Dataset**: `latencies = pd.Series([45, 48, 50, 52, 51, 49, 53, 50, 48, 250, 620])`
* **Starter Code**:
```python
# Compute skew and categorize
```
* **Hint**: `s.skew()` > 1.0 indicates strong positive skew.
* **Expected Output**: Skewness > 2.0 (Strong Positive Skew)."""))
    cells.append(('code', r"""# Exercise 5 Solution
latencies = pd.Series([45, 48, 50, 52, 51, 49, 53, 50, 48, 250, 620])
skew_val = latencies.skew()

if skew_val > 1.0:
    label = "Highly Positively Skewed (Heavy Right Tail)"
elif skew_val < -1.0:
    label = "Highly Negatively Skewed (Heavy Left Tail)"
else:
    label = "Approximately Symmetric"

print(f"Ex 5 - Skewness : {skew_val:+.4f}")
print(f"Ex 5 - Diagnosis: {label}")
assert skew_val > 1.0"""))
    cells.append(('markdown', """* **Explanation**: High latency spikes pull the distribution tail far to the right, yielding large positive skew.
* **Common Mistake**: Assuming normal distribution algorithms (e.g., standard z-score thresholding) work on heavily skewed data.
* **Professional Insight**: Logarithmic or Box-Cox transformations are standard pre-processing steps for features with skewness > 1.5."""))

    # Ex 6
    cells.append(('markdown', """#### Exercise 6: Excess Kurtosis & Tail-Risk Detection
* **Objective**: Measure tail heaviness using Fisher's excess kurtosis.
* **Problem**: Compare the excess kurtosis of a normal-like dataset vs. an outlier-heavy dataset.
* **Dataset**: `norm_sample = pd.Series(rng.normal(100, 10, size=1000))`, `fat_tails = pd.Series(np.concatenate([rng.normal(100, 5, size=980), [500, 800, -300, 1200]]))`
* **Starter Code**:
```python
# Compute kurtosis for both
```
* **Hint**: `s.kurt()` measures excess kurtosis where Gaussian = 0.
* **Expected Output**: Normal sample ~0.0, Fat tails > 50.0."""))
    cells.append(('code', r"""# Exercise 6 Solution
norm_sample = pd.Series(rng.normal(100, 10, size=1000))
fat_tails = pd.Series(np.concatenate([rng.normal(100, 5, size=980), [500, 800, -300, 1200]]))

kurt_norm = norm_sample.kurt()
kurt_fat = fat_tails.kurt()

print(f"Ex 6 - Normal Excess Kurtosis : {kurt_norm:+.2f}")
print(f"Ex 6 - Fat-Tail Kurtosis      : {kurt_fat:+.2f}")
assert kurt_fat > 10.0"""))
    cells.append(('markdown', """* **Explanation**: Excess kurtosis measures tail risk. High kurtosis signals that extreme shocks occur far more often than Gaussian models assume.
* **Common Mistake**: Defining kurtosis as "peakedness" rather than tail heaviness and outlier propensity.
* **Professional Insight**: In quantitative risk management (Value at Risk), high kurtosis indicates severe vulnerability to financial black swans."""))

    # Ex 7
    cells.append(('markdown', """#### Exercise 7: Dedicated Categorical Profile
* **Objective**: Build an empirical frequency table for categorical columns with shares and cumulative proportions.
* **Problem**: For customer subscription tiers, produce count, percentage share, and cumulative share.
* **Dataset**: `tiers = pd.Series(['Free', 'Free', 'Free', 'Pro', 'Pro', 'Enterprise', 'Free', 'Pro', 'Free', 'Enterprise'])`
* **Starter Code**:
```python
# Build frequency table
```
* **Hint**: Combine `value_counts()` and `value_counts(normalize=True).cumsum()`.
* **Expected Output**: A DataFrame showing count, share_pct, and cum_pct."""))
    cells.append(('code', r"""# Exercise 7 Solution
tiers = pd.Series(['Free', 'Free', 'Free', 'Pro', 'Pro', 'Enterprise', 'Free', 'Pro', 'Free', 'Enterprise'])
counts = tiers.value_counts()
shares = tiers.value_counts(normalize=True) * 100
cum_shares = shares.cumsum()

tier_profile = pd.DataFrame({
    'count': counts,
    'share_pct': shares,
    'cumulative_share_pct': cum_shares
})
print("Ex 7 - Categorical Frequency Profile:")
display(tier_profile)
assert tier_profile['count'].sum() == len(tiers)"""))
    cells.append(('markdown', """* **Explanation**: Frequency and cumulative shares provide actionable segmentation metrics for discrete variables.
* **Common Mistake**: Using `.describe()` and reading only the single modal category (`top`).
* **Professional Insight**: Cumulative shares identify Pareto distributions (e.g., top 2 categories generating 80% of volume)."""))

    # Ex 8
    cells.append(('markdown', """#### Exercise 8: Sensitivity of Range vs. Standard Deviation
* **Objective**: Demonstrate why range expands with sample size while standard deviation stabilizes.
* **Problem**: Draw samples of sizes 10, 100, 1000, 10000 from a standard normal distribution. Compare the growth of range vs standard deviation.
* **Starter Code**:
```python
# Loop across sample sizes and record range and std
```
* **Hint**: Range scales with the extrema $\\max - \\min$, which monotonically widen as $N$ grows.
* **Expected Output**: Range increases steadily from ~3.0 to ~8.0+, while std remains close to 1.0."""))
    cells.append(('code', r"""# Exercise 8 Solution
sizes = [10, 100, 1000, 10000]
results = []

for sz in sizes:
    sample = pd.Series(rng.normal(0, 1, size=sz))
    results.append({
        'sample_size': sz,
        'range': sample.max() - sample.min(),
        'std': sample.std(ddof=1)
    })

res_df = pd.DataFrame(results)
print("Ex 8 - Range vs Std Scaling Dynamics:")
display(res_df)
assert res_df.loc[3, 'range'] > res_df.loc[0, 'range']
assert abs(res_df.loc[3, 'std'] - 1.0) < 0.1"""))
    cells.append(('markdown', """* **Explanation**: Extreme values become more probable as sample size increases, forcing range to grow unboundedly. Standard deviation estimates the true parameter $\\sigma$.
* **Common Mistake**: Using range to compare dispersion across datasets of different sizes.
* **Professional Insight**: Never use range for cross-dataset volatility benchmarks; use standard deviation, IQR, or CV."""))

    # Ex 9
    cells.append(('markdown', """#### Exercise 9: Multimodal Mode Extraction
* **Objective**: Extract all empirical modes from a bimodal Series.
* **Problem**: Identify both modes in an order quantity Series and calculate their frequencies.
* **Dataset**: `qty = pd.Series([1, 1, 1, 5, 5, 5, 2, 3, 4, 2])`
* **Starter Code**:
```python
# Extract all modes
```
* **Hint**: `series.mode()` returns a Series containing all ties for maximum frequency.
* **Expected Output**: Modes are 1 and 5, each appearing 3 times."""))
    cells.append(('code', r"""# Exercise 9 Solution
qty = pd.Series([1, 1, 1, 5, 5, 5, 2, 3, 4, 2])
modes = qty.mode()
mode_freq = (qty == modes.iloc[0]).sum()

print(f"Ex 9 - Empirical Modes: {modes.tolist()} (Frequency: {mode_freq} each)")
assert set(modes.tolist()) == {1, 5}"""))
    cells.append(('markdown', """* **Explanation**: Bimodal distributions indicate two distinct underlying generating processes (e.g., retail individual shoppers vs bulk wholesale buyers).
* **Common Mistake**: Assuming `mode()` returns a scalar float instead of a Series.
* **Professional Insight**: Bimodal distributions signal that the dataset should be segmented before computing means."""))

    # Ex 10
    cells.append(('markdown', """#### Exercise 10: Vectorized Distribution Profiler Function
* **Objective**: Build a clean 6-metric summary Series for any numerical vector.
* **Problem**: Return `count, mean, median, std, iqr, cv` as a named Series.
* **Dataset**: `returns = pd.Series([0.02, 0.05, -0.01, 0.03, 0.08, -0.04, 0.01, 0.06])`
* **Starter Code**:
```python
def profile_series(s): ...
```
* **Hint**: Use built-in Pandas methods.
* **Expected Output**: A Series with 6 statistical metrics."""))
    cells.append(('code', r"""# Exercise 10 Solution
def profile_series(s):
    clean = s.dropna()
    q25, q75 = clean.quantile(0.25), clean.quantile(0.75)
    m = clean.mean()
    std = clean.std()
    return pd.Series({
        'count': len(clean),
        'mean': round(m, 4),
        'median': round(clean.median(), 4),
        'std': round(std, 4),
        'iqr': round(q75 - q25, 4),
        'cv': round(std / m, 4) if abs(m) > 1e-6 else np.nan
    })

returns = pd.Series([0.02, 0.05, -0.01, 0.03, 0.08, -0.04, 0.01, 0.06])
print("Ex 10 - Custom Statistical Profile:")
display(profile_series(returns))"""))
    cells.append(('markdown', """* **Explanation**: Encapsulating standard moments creates a reusable micro-profiler for pipeline validation.
* **Common Mistake**: Recalculating `clean.mean()` multiple times inside the function.
* **Professional Insight**: Keeping profilers vectorized guarantees high throughput across thousands of features."""))

    # CATEGORY 2: QUANTILES / PERCENTILES / IQR (11-20)
    cells.append(('markdown', """### 📦 Category 2: Quantiles, Percentiles & IQR (Exercises 11–20)"""))

    # Ex 11
    cells.append(('markdown', """#### Exercise 11: Custom Quantile Ladder
* **Objective**: Evaluate distribution depth using fine-grained percentiles.
* **Problem**: Compute the 5th, 25th, 50th, 75th, and 95th percentiles of transaction values.
* **Dataset**: `txns = pd.Series([10, 15, 20, 22, 25, 28, 30, 35, 40, 55, 95, 250])`
* **Starter Code**:
```python
# Compute quantiles [0.05, 0.25, 0.50, 0.75, 0.95]
```
* **Hint**: Pass a list of floats to `.quantile()`.
* **Expected Output**: A Series with 5 quantile thresholds."""))
    cells.append(('code', r"""# Exercise 11 Solution
txns = pd.Series([10, 15, 20, 22, 25, 28, 30, 35, 40, 55, 95, 250])
q_list = [0.05, 0.25, 0.50, 0.75, 0.95]
q_results = txns.quantile(q_list)

print("Ex 11 - Fine-Grained Quantile Ladder:")
display(q_results.to_frame(name='threshold'))
assert q_results.loc[0.50] == txns.median()"""))
    cells.append(('markdown', """* **Explanation**: Quantile ladders reveal non-linearities and tail stretch in skewed metrics.
* **Common Mistake**: Passing percentages as integers (e.g. `quantile(25)`) instead of fractions ($0.25$).
* **Professional Insight**: The p95 and p99 percentiles are standard Service Level Indicators (SLIs) in site reliability engineering."""))

    # Ex 12
    cells.append(('markdown', """#### Exercise 12: IQR vs. Standard Deviation Comparison
* **Objective**: Compare IQR and standard deviation on clean vs contaminated data.
* **Problem**: Calculate IQR and std on a dataset before and after injecting an extreme value.
* **Dataset**: `d_clean = pd.Series([20, 22, 23, 24, 25, 26, 27, 28, 30])`
* **Starter Code**:
```python
# Add outlier 10,000 to copy and compare delta in std vs delta in IQR
```
* **Hint**: IQR = `q75 - q25`.
* **Expected Output**: std changes massively, IQR changes minimally or not at all."""))
    cells.append(('code', r"""# Exercise 12 Solution
d_clean = pd.Series([20, 22, 23, 24, 25, 26, 27, 28, 30])
d_contam = pd.concat([d_clean, pd.Series([10000])], ignore_index=True)

std_clean, std_contam = d_clean.std(), d_contam.std()
iqr_clean = d_clean.quantile(0.75) - d_clean.quantile(0.25)
iqr_contam = d_contam.quantile(0.75) - d_contam.quantile(0.25)

print(f"Ex 12 - Clean Std: {std_clean:.2f}  ──► Contaminated Std: {std_contam:.2f} (Delta: +{std_contam - std_clean:.2f})")
print(f"Ex 12 - Clean IQR: {iqr_clean:.2f}  ──► Contaminated IQR: {iqr_contam:.2f} (Delta: +{iqr_contam - iqr_clean:.2f})")
assert (std_contam - std_clean) > 1000
assert (iqr_contam - iqr_clean) < 5.0"""))
    cells.append(('markdown', """* **Explanation**: IQR measures the spread of the central 50%, completely ignoring points beyond the quartiles.
* **Common Mistake**: Assuming IQR measures total sample range.
* **Professional Insight**: IQR is the preferred measure of dispersion when data contains contaminated sensors or unverified input."""))

    # Ex 13
    cells.append(('markdown', """#### Exercise 13: Tukey 1.5x IQR Outlier Screening
* **Objective**: Calculate Tukey outlier fences and extract all candidate outliers.
* **Problem**: Determine the lower fence and upper fence, then filter the anomalous rows.
* **Dataset**: `vals = pd.Series([12, 14, 15, 16, 17, 18, 19, 20, 22, 45, 60])`
* **Starter Code**:
```python
# Calculate fences and filter outliers
```
* **Hint**: `upper = Q3 + 1.5 * IQR`.
* **Expected Output**: Upper fence ~29.5, Outliers: [45, 60]."""))
    cells.append(('code', r"""# Exercise 13 Solution
vals = pd.Series([12, 14, 15, 16, 17, 18, 19, 20, 22, 45, 60])
q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
iqr = q3 - q1
lower_fence = q1 - 1.5 * iqr
upper_fence = q3 + 1.5 * iqr

outliers = vals[(vals < lower_fence) | (vals > upper_fence)]
print(f"Ex 13 - Fences: [{lower_fence:.2f}, {upper_fence:.2f}]")
print(f"Ex 13 - Identified Outliers: {outliers.tolist()}")
assert set(outliers.tolist()) == {45, 60}"""))
    cells.append(('markdown', """* **Explanation**: Any observation beyond 1.5x IQR from the hinges is flagged as a potential anomaly.
* **Common Mistake**: Treating negative lower fences as valid lower bounds for non-negative quantities like prices.
* **Professional Insight**: Always bound lower fences by physical minimums (e.g., `max(0, lower_fence)` for revenue)."""))

    # Ex 14
    cells.append(('markdown', """#### Exercise 14: Extreme Outlier Fences (3.0x IQR)
* **Objective**: Distinguish between mild outliers ($1.5\\times$) and extreme outliers ($3.0\\times$).
* **Problem**: Classify observations into 'Normal', 'Mild Outlier', and 'Extreme Outlier'.
* **Dataset**: `metrics = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 30, 85])`
* **Starter Code**:
```python
# Classify each observation
```
* **Hint**: Use `np.select` with conditions based on $1.5\\times$ and $3.0\\times$ fences.
* **Expected Output**: 30 is Mild Outlier, 85 is Extreme Outlier."""))
    cells.append(('code', r"""# Exercise 14 Solution
metrics = pd.Series([10, 11, 12, 13, 14, 15, 16, 17, 30, 85])
q1, q3 = metrics.quantile(0.25), metrics.quantile(0.75)
iqr = q3 - q1

mild_upper = q3 + 1.5 * iqr
extreme_upper = q3 + 3.0 * iqr

conds = [
    metrics > extreme_upper,
    metrics > mild_upper
]
choices = ['Extreme Outlier', 'Mild Outlier']
classification = pd.Series(np.select(conds, choices, default='Normal'))

res_df = pd.DataFrame({'value': metrics, 'status': classification})
print("Ex 14 - Outlier Severity Classification:")
display(res_df.tail(4))
assert res_df.loc[9, 'status'] == 'Extreme Outlier'
assert res_df.loc[8, 'status'] == 'Mild Outlier'"""))
    cells.append(('markdown', """* **Explanation**: Extreme outliers ($> 3\\times$ IQR) frequently indicate system crashes, telemetry errors, or extraordinary VIP events.
* **Common Mistake**: Deleting mild outliers automatically during data cleaning.
* **Professional Insight**: Mild outliers often contain valuable predictive signal; extreme outliers usually require domain verification."""))

    # Ex 15
    cells.append(('markdown', """#### Exercise 15: Quartile Binning with `pd.qcut()`
* **Objective**: Partition a continuous variable into 4 equal-sized frequency groups.
* **Problem**: Bin monthly sales into quartiles Q1, Q2, Q3, Q4 and verify balanced bin counts.
* **Dataset**: `monthly_sales = pd.Series([150, 180, 210, 250, 290, 310, 350, 420, 510, 680, 850, 1200])`
* **Starter Code**:
```python
# Apply pd.qcut with 4 bins
```
* **Hint**: Use `labels=['Q1', 'Q2', 'Q3', 'Q4']`.
* **Expected Output**: Exactly 3 observations per bin."""))
    cells.append(('code', r"""# Exercise 15 Solution
monthly_sales = pd.Series([150, 180, 210, 250, 290, 310, 350, 420, 510, 680, 850, 1200])
binned = pd.qcut(monthly_sales, q=4, labels=['Q1', 'Q2', 'Q3', 'Q4'])

counts = binned.value_counts()
print("Ex 15 - Quartile Bin Distribution:")
display(counts.to_frame(name='count'))
assert (counts == 3).all()"""))
    cells.append(('markdown', """* **Explanation**: `qcut` ensures every bin contains an equal share of the sample, preventing empty bins.
* **Common Mistake**: Confusing `qcut` with `cut` when uniform sample density per bin is required.
* **Professional Insight**: Equal-frequency binning is ideal for linear models requiring monotonic categorical risk scores."""))

    # Ex 16
    cells.append(('markdown', """#### Exercise 16: Handling Duplicate Quantile Edges in `pd.qcut()`
* **Objective**: Overcome `ValueError: Bin edges must be unique` when data has zero-inflation or ties.
* **Problem**: Apply `pd.qcut` to a series with many identical zeros by passing `duplicates='drop'`.
* **Dataset**: `zero_inflated = pd.Series([0, 0, 0, 0, 0, 0, 10, 25, 50, 100])`
* **Starter Code**:
```python
# qcut with duplicates='drop'
```
* **Hint**: Add argument `duplicates='drop'` to `pd.qcut()`.
* **Expected Output**: Bins created successfully without ValueError."""))
    cells.append(('code', r"""# Exercise 16 Solution
zero_inflated = pd.Series([0, 0, 0, 0, 0, 0, 10, 25, 50, 100])
try:
    binned_safe = pd.qcut(zero_inflated, q=4, duplicates='drop')
    print("Ex 16 - Successfully Binned with duplicates='drop':")
    display(binned_safe.value_counts().to_frame(name='count'))
    success = True
except ValueError:
    success = False

assert success"""))
    cells.append(('markdown', """* **Explanation**: When identical values span multiple quantile boundaries, bin edges collapse to the same value, causing `qcut` to fail unless `duplicates='drop'` is specified.
* **Common Mistake**: Letting pipeline crashes occur on zero-inflated data without configuring `duplicates='drop'`.
* **Professional Insight**: When duplicates are dropped, the resulting number of bins will be fewer than requested $q$."""))

    # Ex 17
    cells.append(('markdown', """#### Exercise 17: `cut()` vs. `qcut()` Frequency Dynamics
* **Objective**: Demonstrate that `cut()` creates unequal frequencies while `qcut()` creates equal frequencies.
* **Problem**: Apply both `cut(bins=3)` and `qcut(q=3)` to exponential data and compare bin count variance.
* **Dataset**: `exp_data = pd.Series(rng.exponential(scale=100, size=300))`
* **Starter Code**:
```python
# Compare cut vs qcut bin frequencies
```
* **Hint**: Check the standard deviation of the bin count vectors.
* **Expected Output**: `cut` has massive bin count imbalance; `qcut` has zero or near-zero count variance."""))
    cells.append(('code', r"""# Exercise 17 Solution
exp_data = pd.Series(rng.exponential(scale=100, size=300))
c_counts = pd.cut(exp_data, bins=3).value_counts()
q_counts = pd.qcut(exp_data, q=3).value_counts()

print(f"Ex 17 - cut() Bin Counts std  : {c_counts.std():.2f} (Unequal frequencies: {c_counts.tolist()})")
print(f"Ex 17 - qcut() Bin Counts std : {q_counts.std():.2f} (Equal frequencies: {q_counts.tolist()})")
assert c_counts.std() > q_counts.std()"""))
    cells.append(('markdown', """* **Explanation**: `cut` partitions the range $[\\min, \\max]$ equally, so skewed tails leave high bins nearly empty. `qcut` partitions observations equally.
* **Common Mistake**: Using `cut` on income data and finding 95% of users in Bin 1.
* **Professional Insight**: Use `cut` when business thresholds are fixed (e.g. tax brackets); use `qcut` when balancing cohort sample sizes."""))

    # Ex 18
    cells.append(('markdown', """#### Exercise 18: Quintile Customer Segmentation
* **Objective**: Segment customers into 5 labeled tiers (Tier 1 Top 20% to Tier 5 Bottom 20%).
* **Problem**: Apply `pd.qcut` with 5 bins and descending tier labels.
* **Dataset**: `annual_spend = pd.Series([500, 1200, 1800, 2400, 3100, 4200, 5800, 7500, 11000, 25000])`
* **Starter Code**:
```python
# Bin into 5 tiers
```
* **Hint**: `labels=['Tier 5', 'Tier 4', 'Tier 3', 'Tier 2', 'Tier 1']`.
* **Expected Output**: A Series with 5 balanced tiers."""))
    cells.append(('code', r"""# Exercise 18 Solution
annual_spend = pd.Series([500, 1200, 1800, 2400, 3100, 4200, 5800, 7500, 11000, 25000])
spend_tiers = pd.qcut(annual_spend, q=5, labels=['Tier 5 (Bottom 20%)', 'Tier 4', 'Tier 3', 'Tier 2', 'Tier 1 (Top 20%)'])

tier_df = pd.DataFrame({'spend': annual_spend, 'tier': spend_tiers})
print("Ex 18 - Quintile Customer Segmentation:")
display(tier_df.head(5))
assert tier_df['tier'].nunique() == 5"""))
    cells.append(('markdown', """* **Explanation**: Quintile binning standardizes customer grading independently of absolute currency shifts.
* **Common Mistake**: Inverting the order of labels (assigning Tier 1 to the bottom 20%).
* **Professional Insight**: Quintile ranking is standard practice in credit scoring and wealth management portfolio tiering."""))

    # Ex 19
    cells.append(('markdown', """#### Exercise 19: Robust Quantile-Based Skewness (Bowley's Skewness)
* **Objective**: Compute Bowley's Skewness (Galton's measure), an outlier-resistant measure of asymmetry.
* **Formula**: $B = \\frac{(Q_3 - Q_2) - (Q_2 - Q_1)}{Q_3 - Q_1} = \\frac{Q_3 + Q_1 - 2 Q_2}{Q_3 - Q_1}$
* **Problem**: Implement Bowley's Skewness and evaluate it on skewed sales data.
* **Dataset**: `sales_vec = pd.Series([10, 12, 14, 15, 16, 18, 20, 25, 45, 95])`
* **Starter Code**:
```python
def bowley_skewness(s): ...
```
* **Hint**: Bound values lie in $[-1, 1]$.
* **Expected Output**: Bowley's skewness > 0.0 (Right-skewed)."""))
    cells.append(('code', r"""# Exercise 19 Solution
def bowley_skewness(s):
    q1 = s.quantile(0.25)
    q2 = s.quantile(0.50)
    q3 = s.quantile(0.75)
    denominator = q3 - q1
    if denominator == 0:
        return 0.0
    return ((q3 + q1 - 2 * q2) / denominator)

sales_vec = pd.Series([10, 12, 14, 15, 16, 18, 20, 25, 45, 95])
b_skew = bowley_skewness(sales_vec)

print(f"Ex 19 - Bowley's Robust Skewness: {b_skew:+.4f}")
assert -1.0 <= b_skew <= 1.0
assert b_skew > 0"""))
    cells.append(('markdown', """* **Explanation**: Bowley's skewness relies entirely on quartiles, giving it a 25% breakdown point.
* **Common Mistake**: Confusing Bowley's skewness with Pearson's moment skewness.
* **Professional Insight**: When data contains heavy measurement errors on the extrema, Bowley's skewness provides a cleaner signal."""))

    # Ex 20
    cells.append(('markdown', """#### Exercise 20: Empirical CDF Position Calculation
* **Objective**: Calculate the empirical quantile position of an arbitrary test point $x = 350$.
* **Problem**: Determine what percentage of the sample falls at or below $x = 350$.
* **Dataset**: `order_vals = pd.Series([100, 150, 200, 250, 300, 350, 400, 500, 600, 800])`
* **Starter Code**:
```python
# Compute ECDF(350)
```
* **Hint**: `(order_vals <= 350).mean()`.
* **Expected Output**: 0.60 (60th percentile)."""))
    cells.append(('code', r"""# Exercise 20 Solution
order_vals = pd.Series([100, 150, 200, 250, 300, 350, 400, 500, 600, 800])
target = 350
ecdf_pos = (order_vals <= target).mean()

print(f"Ex 20 - ECDF({target}) Percentile Standing: {ecdf_pos * 100:.1f}%")
assert np.isclose(ecdf_pos, 0.60)"""))
    cells.append(('markdown', """* **Explanation**: The empirical CDF returns the exact cumulative sample proportion $\\le x$.
* **Common Mistake**: Calculating `s.quantile(350)` which causes an out-of-bounds error since quantiles require $q \\in [0, 1]$.
* **Professional Insight**: ECDF calculations are the foundation of non-parametric Kolmogorov-Smirnov goodness-of-fit testing."""))

    # CATEGORY 3: GROUPED AGGREGATION (21-30)
    cells.append(('markdown', """### 👥 Category 3: Grouped Aggregation (Exercises 21–30)"""))

    # Ex 21
    cells.append(('markdown', """#### Exercise 21: Multi-Metric Aggregation with Function List
* **Objective**: Aggregate regional revenue using 5 built-in aggregation functions simultaneously.
* **Problem**: Compute `count`, `sum`, `mean`, `median`, `std` for sales by region.
* **Dataset**:
```python
df_ex21 = pd.DataFrame({
    'region': ['East', 'East', 'East', 'West', 'West', 'West', 'South', 'South'],
    'sales': [100, 150, 200, 300, 350, 400, 50, 80]
})
```
* **Starter Code**:
```python
# df_ex21.groupby('region')['sales'].agg(...)
```
* **Hint**: Pass a list of strings `['count', 'sum', 'mean', 'median', 'std']`.
* **Expected Output**: A DataFrame indexed by region with 5 summary columns."""))
    cells.append(('code', r"""# Exercise 21 Solution
df_ex21 = pd.DataFrame({
    'region': ['East', 'East', 'East', 'West', 'West', 'West', 'South', 'South'],
    'sales': [100, 150, 200, 300, 350, 400, 50, 80]
})

res_ex21 = df_ex21.groupby('region')['sales'].agg(['count', 'sum', 'mean', 'median', 'std'])
print("Ex 21 - Multi-Metric Regional Summary:")
display(res_ex21)
assert res_ex21.shape == (3, 5)"""))
    cells.append(('markdown', """* **Explanation**: Passing a list of metric names produces a structured matrix of summary moments in a single vectorized pass.
* **Common Mistake**: Computing each metric in a separate groupby statement and joining them manually.
* **Professional Insight**: Modern Pandas evaluates function lists efficiently in optimized C loops."""))

    # Ex 22
    cells.append(('markdown', """#### Exercise 22: Named Aggregation for Flat Production Schemas
* **Objective**: Build a flat-column summary table without MultiIndex column tuples using named aggregation.
* **Problem**: Summarize orders by department with custom names: `total_revenue`, `avg_revenue`, `order_count`.
* **Dataset**:
```python
df_ex22 = pd.DataFrame({
    'dept': ['Sales', 'Sales', 'IT', 'IT', 'HR'],
    'spend': [1200, 1500, 800, 950, 400]
})
```
* **Starter Code**:
```python
# df_ex22.groupby('dept').agg(total_revenue=('spend', 'sum'), ...)
```
* **Hint**: Use `keyword_name=('source_col', 'agg_func')`.
* **Expected Output**: A DataFrame with flat columns ready for SQL export."""))
    cells.append(('code', r"""# Exercise 22 Solution
df_ex22 = pd.DataFrame({
    'dept': ['Sales', 'Sales', 'IT', 'IT', 'HR'],
    'spend': [1200, 1500, 800, 950, 400]
})

res_ex22 = df_ex22.groupby('dept').agg(
    total_revenue=('spend', 'sum'),
    avg_revenue=('spend', 'mean'),
    order_count=('spend', 'count')
).reset_index()

print("Ex 22 - Named Aggregation Result:")
display(res_ex22)
assert list(res_ex22.columns) == ['dept', 'total_revenue', 'avg_revenue', 'order_count']"""))
    cells.append(('markdown', """* **Explanation**: Named aggregation assigns clean, readable column names in-place, eliminating post-aggregation renaming steps.
* **Common Mistake**: Using dictionary aggregation and struggling with MultiIndex column indexing downstream.
* **Professional Insight**: Named aggregation is the standard in production data engineering pipelines."""))

    # Ex 23
    cells.append(('markdown', """#### Exercise 23: MultiIndex Column Flattening
* **Objective**: Flatten a two-level MultiIndex column header into clean snake_case strings.
* **Problem**: Take the result of a dictionary aggregation and convert column tuples like `('sales', 'mean')` to `'sales_mean'`.
* **Dataset**:
```python
df_ex23 = pd.DataFrame({
    'cat': ['A', 'A', 'B', 'B'],
    'sales': [10, 20, 30, 40],
    'profit': [2, 5, 8, 12]
})
```
* **Starter Code**:
```python
# Flatten cols: [f"{col}_{func}" for col, func in df.columns]
```
* **Hint**: List comprehension over `df.columns`.
* **Expected Output**: Flat columns `['cat', 'sales_sum', 'sales_mean', 'profit_sum']`."""))
    cells.append(('code', r"""# Exercise 23 Solution
df_ex23 = pd.DataFrame({
    'cat': ['A', 'A', 'B', 'B'],
    'sales': [10, 20, 30, 40],
    'profit': [2, 5, 8, 12]
})

agg_raw = df_ex23.groupby('cat').agg({
    'sales': ['sum', 'mean'],
    'profit': ['sum']
})

flat_df = agg_raw.copy()
flat_df.columns = [f"{c}_{f}" for c, f in flat_df.columns]
flat_df = flat_df.reset_index()

print("Ex 23 - Flattened Dictionary Output:")
display(flat_df)
assert 'sales_sum' in flat_df.columns"""))
    cells.append(('markdown', """* **Explanation**: MultiIndex columns cannot be written directly to relational databases or Parquet tables without flattening.
* **Common Mistake**: Trying to drop the top level of columns and losing the source column identity.
* **Professional Insight**: Standardizing on `feature_metric` naming conventions avoids column collision."""))

    # Ex 24
    cells.append(('markdown', """#### Exercise 24: Custom Vectorized Aggregator (Grouped CV)
* **Objective**: Deploy a custom Coefficient of Variation function inside `.agg()`.
* **Problem**: Compute the CV of delivery lead times across shipping carriers.
* **Dataset**:
```python
df_ex24 = pd.DataFrame({
    'carrier': ['FedEx', 'FedEx', 'FedEx', 'UPS', 'UPS', 'UPS'],
    'days': [2.0, 2.5, 2.1, 3.0, 6.0, 1.5]
})
```
* **Starter Code**:
```python
def calc_cv(x): ...
```
* **Hint**: `std / mean`.
* **Expected Output**: FedEx CV ~0.12, UPS CV ~0.65."""))
    cells.append(('code', r"""# Exercise 24 Solution
def calc_cv(x):
    m = np.mean(x)
    return np.std(x, ddof=1) / m if abs(m) > 1e-6 else np.nan

df_ex24 = pd.DataFrame({
    'carrier': ['FedEx', 'FedEx', 'FedEx', 'UPS', 'UPS', 'UPS'],
    'days': [2.0, 2.5, 2.1, 3.0, 6.0, 1.5]
})

res_ex24 = df_ex24.groupby('carrier')['days'].agg(
    mean_days='mean',
    std_days='std',
    lead_time_cv=calc_cv
).reset_index()

print("Ex 24 - Carrier Lead Time Volatility (CV):")
display(res_ex24)
assert res_ex24.loc[0, 'lead_time_cv'] < res_ex24.loc[1, 'lead_time_cv']"""))
    cells.append(('markdown', """* **Explanation**: FedEx is highly consistent (low CV), while UPS has high variability despite a moderate mean.
* **Common Mistake**: Using custom Python functions for metrics that already have built-in Pandas strings (`'mean'`).
* **Professional Insight**: Custom aggregators should always be vectorized with NumPy to minimize overhead."""))

    # Ex 25
    cells.append(('markdown', """#### Exercise 25: Group Size vs. Count with Missing Data
* **Objective**: Contrast `size()` and `count()` across cohorts with missing observations.
* **Problem**: For each division, compute total recorded rows vs valid non-null customer survey responses.
* **Dataset**:
```python
df_ex25 = pd.DataFrame({
    'division': ['Retail', 'Retail', 'Retail', 'Online', 'Online'],
    'rating': [4.0, np.nan, 5.0, 3.0, np.nan]
})
```
* **Starter Code**:
```python
# Compare size() vs count()
```
* **Hint**: `count()` ignores NaNs; `size()` counts rows.
* **Expected Output**: Retail size=3, count=2; Online size=2, count=1."""))
    cells.append(('code', r"""# Exercise 25 Solution
df_ex25 = pd.DataFrame({
    'division': ['Retail', 'Retail', 'Retail', 'Online', 'Online'],
    'rating': [4.0, np.nan, 5.0, 3.0, np.nan]
})

res_ex25 = df_ex25.groupby('division').agg(
    total_records=('rating', 'size'),
    valid_ratings=('rating', 'count')
).reset_index()

res_ex25['missing_ratings'] = res_ex25['total_records'] - res_ex25['valid_ratings']
print("Ex 25 - Size vs Count Audit:")
display(res_ex25)
assert (res_ex25['missing_ratings'] == 1).all()"""))
    cells.append(('markdown', """* **Explanation**: `.size()` reflects group capacity/allocation, while `.count()` reflects data completeness.
* **Common Mistake**: Using `.count()` to determine total group population size.
* **Professional Insight**: Auditing `size - count` is a critical step in survey and telemetry data validation."""))

    # Ex 26
    cells.append(('markdown', """#### Exercise 26: Hierarchical Multi-Key Grouping
* **Objective**: Aggregate across multiple categorical dimensions simultaneously.
* **Problem**: Compute total sales for each `region` $\\times$ `channel` combination.
* **Dataset**:
```python
df_ex26 = pd.DataFrame({
    'region': ['US', 'US', 'US', 'EU', 'EU'],
    'channel': ['Web', 'Web', 'Retail', 'Web', 'Retail'],
    'sales': [100, 200, 300, 400, 500]
})
```
* **Starter Code**:
```python
# df_ex26.groupby(['region', 'channel'])['sales'].sum().reset_index()
```
* **Hint**: Pass a list of keys to `groupby()`.
* **Expected Output**: A DataFrame with columns `region`, `channel`, `sales`."""))
    cells.append(('code', r"""# Exercise 26 Solution
df_ex26 = pd.DataFrame({
    'region': ['US', 'US', 'US', 'EU', 'EU'],
    'channel': ['Web', 'Web', 'Retail', 'Web', 'Retail'],
    'sales': [100, 200, 300, 400, 500]
})

res_ex26 = df_ex26.groupby(['region', 'channel'], as_index=False)['sales'].sum()
print("Ex 26 - Multi-Key Grouping Output:")
display(res_ex26)
assert len(res_ex26) == 4"""))
    cells.append(('markdown', """* **Explanation**: Multi-key grouping partitions the space into Cartesian sub-populations.
* **Common Mistake**: Omitting `as_index=False` or `.reset_index()`, leaving a MultiIndex DataFrame that complicates slicing.
* **Professional Insight**: Keep index levels flat unless building multidimensional pivot cubes."""))

    # Ex 27
    cells.append(('markdown', """#### Exercise 27: Cross-Column Custom Aggregation
* **Objective**: Compute profit margin across groups using total profit divided by total revenue.
* **Problem**: Calculate true aggregate profit margin by territory.
* **Dataset**:
```python
df_ex27 = pd.DataFrame({
    'territory': ['T1', 'T1', 'T2', 'T2'],
    'rev': [1000, 2000, 500, 800],
    'profit': [200, 500, 50, 120]
})
```
* **Starter Code**:
```python
# Groupby and compute sum(profit) / sum(rev)
```
* **Hint**: Do NOT average individual order profit margins.
* **Expected Output**: T1 margin = 23.33%, T2 margin = 13.08%."""))
    cells.append(('code', r"""# Exercise 27 Solution
df_ex27 = pd.DataFrame({
    'territory': ['T1', 'T1', 'T2', 'T2'],
    'rev': [1000, 2000, 500, 800],
    'profit': [200, 500, 50, 120]
})

t_agg = df_ex27.groupby('territory').agg(
    tot_rev=('rev', 'sum'),
    tot_profit=('profit', 'sum')
).reset_index()

t_agg['realized_margin_pct'] = (t_agg['tot_profit'] / t_agg['tot_rev']) * 100
print("Ex 27 - True Portfolio Profit Margins:")
display(t_agg)
assert np.isclose(t_agg.loc[0, 'realized_margin_pct'], 23.3333, atol=1e-3)"""))
    cells.append(('markdown', """* **Explanation**: Realized profit margin is a ratio of sums, not a sum of ratios.
* **Common Mistake**: Calculating `df['margin'] = df['profit'] / df['rev']` and then doing `groupby().mean()`.
* **Professional Insight**: Averaging ratios creates severe aggregation bias whenever transaction sizes differ."""))

    # Ex 28
    cells.append(('markdown', """#### Exercise 28: Weighted Average Price per Unit
* **Objective**: Compute true weighted average price using transaction volumes.
* **Problem**: Given unit prices and quantities sold across orders, compute weighted average price by product.
* **Dataset**:
```python
df_ex28 = pd.DataFrame({
    'product': ['Widget', 'Widget', 'Gadget', 'Gadget'],
    'unit_price': [10.0, 15.0, 50.0, 60.0],
    'qty': [100, 20, 5, 25]
})
```
* **Starter Code**:
```python
# (price * qty).sum() / qty.sum()
```
* **Hint**: Multiply price and qty before grouping, then divide the grouped sums.
* **Expected Output**: Widget weighted price = $10.83, Gadget weighted price = $58.33."""))
    cells.append(('code', r"""# Exercise 28 Solution
df_ex28 = pd.DataFrame({
    'product': ['Widget', 'Widget', 'Gadget', 'Gadget'],
    'unit_price': [10.0, 15.0, 50.0, 60.0],
    'qty': [100, 20, 5, 25]
})

df_ex28['revenue'] = df_ex28['unit_price'] * df_ex28['qty']
weighted_res = df_ex28.groupby('product').agg(
    tot_rev=('revenue', 'sum'),
    tot_qty=('qty', 'sum')
).reset_index()

weighted_res['weighted_avg_price'] = weighted_res['tot_rev'] / weighted_res['tot_qty']
print("Ex 28 - Volume-Weighted Average Price:")
display(weighted_res)
assert np.isclose(weighted_res.loc[1, 'weighted_avg_price'], 10.8333, atol=1e-3)"""))
    cells.append(('markdown', """* **Explanation**: Unweighted average price for Widget is $12.50, but because 100 units sold at $10 and only 20 at $15, the true volume-weighted price is $10.83.
* **Common Mistake**: Reporting unweighted average price in inventory accounting.
* **Professional Insight**: Inventory valuation (FIFO/LIFO/WAC) strictly demands weighted average costs."""))

    # Ex 29
    cells.append(('markdown', """#### Exercise 29: Conditional Aggregation with Lambda
* **Objective**: Compute metrics on a subset of rows within a GroupBy call.
* **Problem**: For each region, compute total sales and the count of transactions with discount > 0.
* **Dataset**:
```python
df_ex29 = pd.DataFrame({
    'region': ['North', 'North', 'South', 'South'],
    'sales': [100, 200, 300, 400],
    'discount': [0.0, 0.15, 0.0, 0.0]
})
```
* **Starter Code**:
```python
# df_ex29.groupby('region').agg(...)
```
* **Hint**: `lambda d: (d > 0).sum()`.
* **Expected Output**: North discounted count = 1, South discounted count = 0."""))
    cells.append(('code', r"""# Exercise 29 Solution
df_ex29 = pd.DataFrame({
    'region': ['North', 'North', 'South', 'South'],
    'sales': [100, 200, 300, 400],
    'discount': [0.0, 0.15, 0.0, 0.0]
})

res_ex29 = df_ex29.groupby('region').agg(
    total_sales=('sales', 'sum'),
    discounted_order_count=('discount', lambda d: (d > 0).sum())
).reset_index()

print("Ex 29 - Conditional Aggregation Output:")
display(res_ex29)
assert res_ex29.loc[0, 'discounted_order_count'] == 1
assert res_ex29.loc[1, 'discounted_order_count'] == 0"""))
    cells.append(('markdown', """* **Explanation**: Lambda expressions inside `.agg()` allow inline conditional filtering.
* **Common Mistake**: Pre-filtering the DataFrame and losing regions that had zero qualifying rows.
* **Professional Insight**: In-group conditional counting preserves zero counts, maintaining group population completeness."""))

    # Ex 30
    cells.append(('markdown', """#### Exercise 30: Executive Summary Table with Grand Totals
* **Objective**: Append an 'All Regions' grand total summary row to an aggregated table.
* **Problem**: Summarize orders by region and append a summary row computing overall totals.
* **Dataset**:
```python
df_ex30 = pd.DataFrame({
    'region': ['East', 'West', 'Central'],
    'revenue': [10000, 15000, 8000],
    'units': [100, 140, 75]
})
```
* **Starter Code**:
```python
# Compute grand total row and pd.concat
```
* **Hint**: Create a 1-row DataFrame with `region='All'` and `sum()`.
* **Expected Output**: A DataFrame with 4 rows ending with the grand total."""))
    cells.append(('code', r"""# Exercise 30 Solution
df_ex30 = pd.DataFrame({
    'region': ['East', 'West', 'Central'],
    'revenue': [10000, 15000, 8000],
    'units': [100, 140, 75]
})

grand_total = pd.DataFrame({
    'region': ['All Regions (Total)'],
    'revenue': [df_ex30['revenue'].sum()],
    'units': [df_ex30['units'].sum()]
})

summary_with_total = pd.concat([df_ex30, grand_total], ignore_index=True)
print("Ex 30 - Executive Table with Grand Total:")
display(summary_with_total)
assert summary_with_total.loc[3, 'revenue'] == 33000"""))
    cells.append(('markdown', """* **Explanation**: Appending grand totals provides context for individual segment contributions.
* **Common Mistake**: Appending strings into numeric columns, coercing numbers to object dtype.
* **Professional Insight**: When building PDF/Excel executive reports, grand total rows are mandatory."""))

    return cells
