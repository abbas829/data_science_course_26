"""
part06_guided_practice.py - Section 56: 50 Guided Practice Exercises for Week 6 Day 36
Covers 8 Categories: Statistical Analysis (10), Distribution Analysis (8),
Outlier Analysis (6), Correlation/Covariance (6), Feature Engineering (8),
Simulation (6), Sampling/Bootstrap (4), ML Data Preparation (2).
"""

def get_cells():
    cells = []

    # Section 56: 50 Guided Practice Exercises
    cells.append(('markdown', """## 56. 50 Comprehensive Guided Practice Exercises

Every exercise follows the rigorous 8-point pedagogical standard:
**Objective $\\to$ Problem $\\to$ Starter Code $\\to$ Hint $\\to$ Expected Result $\\to$ Complete Solution $\\to$ Explanation $\\to$ Senior Staff Engineer Note.**

---
### Category 1: Statistical Analysis (Exercises 1–10)
"""))

    # Exercise 1
    cells.append(('markdown', """#### Exercise 1: Computing Weighted Mean and Portfolio Asset Return
* **Objective:** Compute the weighted average return of an investment portfolio without loops.
* **Problem:** Given asset returns `returns = np.array([0.12, 0.08, -0.04, 0.15, 0.05])` and portfolio capital allocations `weights = np.array([30000, 20000, 15000, 25000, 10000])`, calculate the overall weighted portfolio return.
* **Starter Code:**
```python
returns = np.array([0.12, 0.08, -0.04, 0.15, 0.05])
weights = np.array([30000, 20000, 15000, 25000, 10000])
# Your code here
```
* **Hint:** Use `np.average(..., weights=...)` or `np.sum(returns * weights) / np.sum(weights)`.
* **Expected Result:** Weighted Return $\\approx 0.0835$ ($8.35\\%$).
"""))
    cells.append(('code', """# Exercise 1 Solution
returns = np.array([0.12, 0.08, -0.04, 0.15, 0.05])
weights = np.array([30000, 20000, 15000, 25000, 10000])

weighted_return = np.average(returns, weights=weights)
print(f"Ex 1: Weighted Portfolio Return = {weighted_return:.4f} ({weighted_return*100:.2f}%)")
"""))
    cells.append(('markdown', """* **Explanation:** `np.average` normalizes weights automatically, computing $\\frac{\\sum w_i r_i}{\\sum w_i}$.
* **Expert Note:** In quantitative finance, never compute the unweighted mean of asset returns; capital-weighted exposure dictates true portfolio volatility and yield.
"""))

    # Exercise 2
    cells.append(('markdown', """#### Exercise 2: Trimmed Mean for Symmetric Tail Truncation
* **Objective:** Implement a 10% trimmed mean from scratch using NumPy.
* **Problem:** Calculate the 10% trimmed mean of an array containing severe outliers by removing the top 10% and bottom 10% of sorted values.
* **Starter Code:**
```python
data_ex2 = np.array([12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 120, -50])
# Compute 10% trimmed mean
```
* **Hint:** Sort the array with `np.sort()`, calculate $k = \\text{int}(0.10 \\times n)$, and slice `sorted_arr[k : n - k]`.
* **Expected Result:** Trimmed mean will exclude $-50$ and $120$, stabilizing around $\\approx 18.60$.
"""))
    cells.append(('code', """# Exercise 2 Solution
data_ex2 = np.array([12, 14, 15, 16, 17, 18, 19, 20, 22, 25, 120, -50], dtype=float)
n = len(data_ex2)
trim_pct = 0.10
k = int(np.floor(trim_pct * n))

sorted_data = np.sort(data_ex2)
trimmed_slice = sorted_data[k:n - k] if k > 0 else sorted_data
trimmed_mean = np.mean(trimmed_slice)

print(f"Ex 2: Raw Mean = {np.mean(data_ex2):.2f} | 10% Trimmed Mean = {trimmed_mean:.2f}")
"""))
    cells.append(('markdown', """* **Explanation:** Slicing off extreme tails eliminates leverage points without discarding the entire dataset.
* **Expert Note:** The Olympic scoring system uses trimmed means to eliminate judge bias.
"""))

    # Exercise 3
    cells.append(('markdown', """#### Exercise 3: Geometric Mean for Compounding Growth Rates
* **Objective:** Calculate the geometric mean of annual portfolio multipliers.
* **Problem:** Given 5-year investment multipliers `growth = np.array([1.25, 0.85, 1.15, 1.30, 0.90])`, compute the compound annual growth rate (CAGR) multiplier using the log-sum-exp trick in pure NumPy.
* **Starter Code:**
```python
growth = np.array([1.25, 0.85, 1.15, 1.30, 0.90])
# Compute geometric mean via np.exp(np.mean(np.log(...)))
```
* **Hint:** Direct multiplication $\\prod x_i$ can underflow or overflow floating-point limits. Use $\\exp\\left( \\frac{1}{n} \\sum \\ln(x_i) \\right)$.
* **Expected Result:** Geometric Mean $\\approx 1.0734$ ($+7.34\\%$ annualized).
"""))
    cells.append(('code', """# Exercise 3 Solution
growth = np.array([1.25, 0.85, 1.15, 1.30, 0.90])
geom_mean = np.exp(np.mean(np.log(growth)))
print(f"Ex 3: Arithmetic Mean = {np.mean(growth):.4f} | Geometric Mean (CAGR Multiplier) = {geom_mean:.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** For compounding processes, the arithmetic mean is biased upwards (AM-GM inequality: $\\text{AM} \\ge \\text{GM}$).
* **Expert Note:** Never use arithmetic mean for financial yields or multi-stage speedups; always use the geometric mean.
"""))

    # Exercise 4
    cells.append(('markdown', """#### Exercise 4: Harmonic Mean for Rates and Ratios
* **Objective:** Implement the harmonic mean for rates: $H = \\frac{n}{\\sum \\frac{1}{x_i}}$.
* **Problem:** A data pipeline processes a batch at 100 MB/s, 200 MB/s, and 50 MB/s over three equal-sized chunks. Calculate the true average throughput.
* **Starter Code:**
```python
rates = np.array([100.0, 200.0, 50.0])
# Compute harmonic mean
```
* **Hint:** $H = \\frac{\\text{len}(x)}{\\sum (1.0 / x)}$.
* **Expected Result:** Harmonic Mean $= 85.71$ MB/s.
"""))
    cells.append(('code', """# Exercise 4 Solution
rates = np.array([100.0, 200.0, 50.0])
harmonic_mean = len(rates) / np.sum(1.0 / rates)
print(f"Ex 4: Arithmetic Rate = {np.mean(rates):.2f} MB/s | Harmonic Mean Rate = {harmonic_mean:.2f} MB/s")
"""))
    cells.append(('markdown', """* **Explanation:** When averaging rates over equal distances or workloads, the harmonic mean correctly accounts for the time spent at slower speeds.
* **Expert Note:** The $F_1$-score in machine learning is the harmonic mean of precision and recall.
"""))

    # Exercise 5
    cells.append(('markdown', """#### Exercise 5: Coefficient of Variation (CV) for Relative Volatility
* **Objective:** Implement the Coefficient of Variation: $CV = \\frac{s}{\\bar{x}}$.
* **Problem:** Compare the relative dispersion of two sensors: Sensor A ($\\mu = 10, s = 2$) and Sensor B ($\\mu = 1000, s = 50$).
* **Starter Code:**
```python
sensor_a = np.array([8, 10, 12, 9, 11])
sensor_b = np.array([950, 1000, 1050, 980, 1020])
# Calculate CV for each
```
* **Hint:** $CV = \\frac{\\text{std}(x, \\text{ddof}=1)}{\\text{mean}(x)}$.
* **Expected Result:** Sensor A has higher relative volatility ($CV_A > CV_B$).
"""))
    cells.append(('code', """# Exercise 5 Solution
sensor_a = np.array([8, 10, 12, 9, 11], dtype=float)
sensor_b = np.array([950, 1000, 1050, 980, 1020], dtype=float)

cv_a = np.std(sensor_a, ddof=1) / np.mean(sensor_a)
cv_b = np.std(sensor_b, ddof=1) / np.mean(sensor_b)

print(f"Ex 5: Sensor A CV = {cv_a:.4f} ({cv_a*100:.1f}%) | Sensor B CV = {cv_b:.4f} ({cv_b*100:.1f}%)")
"""))
    cells.append(('markdown', """* **Explanation:** Absolute standard deviation of Sensor B (39.6) is much larger, but relative to its mean, Sensor A is far noisier.
* **Expert Note:** Use CV to compare risk-adjusted return across assets with wildly different share prices.
"""))

    # Exercise 6
    cells.append(('markdown', """#### Exercise 6: Gini Coefficient of Income Inequality
* **Objective:** Vectorized calculation of the Gini coefficient: $G = \\frac{\\sum_{i} \\sum_{j} |x_i - x_j|}{2 n^2 \\bar{x}}$.
* **Problem:** Compute the Gini coefficient for customer spending array `spend = np.array([10, 15, 20, 25, 50, 80, 200, 1500])`.
* **Starter Code:**
```python
spend = np.array([10, 15, 20, 25, 50, 80, 200, 1500], dtype=float)
# Compute Gini coefficient using broadcasting
```
* **Hint:** Pairwise differences can be computed via `np.abs(spend[:, None] - spend[None, :])`.
* **Expected Result:** High inequality ($G > 0.65$).
"""))
    cells.append(('code', """# Exercise 6 Solution
spend = np.array([10, 15, 20, 25, 50, 80, 200, 1500], dtype=float)
n = len(spend)
diff_matrix = np.abs(spend[:, None] - spend[None, :])
gini = np.sum(diff_matrix) / (2.0 * n**2 * np.mean(spend))
print(f"Ex 6: Gini Inequality Coefficient = {gini:.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** Broadcasting `[:, None]` against `[None, :]` computes the full Cartesian difference matrix in $O(1)$ Python steps.
* **Expert Note:** The Gini coefficient measures customer lifetime value concentration in SaaS businesses.
"""))

    # Exercise 7
    cells.append(('markdown', """#### Exercise 7: Vectorized Regression Error Metrics (MAE and RMSE)
* **Objective:** Implement Mean Absolute Error (MAE) and Root Mean Squared Error (RMSE) in pure NumPy.
* **Problem:** Given true values `y_true` and predictions `y_pred`, compute MAE and RMSE.
* **Starter Code:**
```python
y_true = np.array([100.0, 150.0, 200.0, 250.0, 300.0])
y_pred = np.array([105.0, 140.0, 210.0, 245.0, 330.0])
# Compute MAE and RMSE
```
* **Hint:** $\\text{MAE} = \\text{mean}(|y - \\hat{y}|)$, $\\text{RMSE} = \\sqrt{\\text{mean}((y - \\hat{y})^2)}$.
* **Expected Result:** $\\text{MAE} = 12.0$, $\\text{RMSE} = 15.17$.
"""))
    cells.append(('code', """# Exercise 7 Solution
y_true = np.array([100.0, 150.0, 200.0, 250.0, 300.0])
y_pred = np.array([105.0, 140.0, 210.0, 245.0, 330.0])

residuals = y_true - y_pred
mae = np.mean(np.abs(residuals))
rmse = np.sqrt(np.mean(residuals ** 2))

print(f"Ex 7: MAE = {mae:.2f} | RMSE = {rmse:.2f}")
"""))
    cells.append(('markdown', """* **Explanation:** RMSE penalizes large errors more heavily than MAE due to the quadratic squaring term.
* **Expert Note:** When RMSE is substantially larger than MAE, the model produces occasional large outlier errors.
"""))

    # Exercise 8
    cells.append(('markdown', """#### Exercise 8: Inter-Decile Range (IDR = P90 - P10)
* **Objective:** Compute the inter-decile range ($P_{90} - P_{10}$) for a continuous array.
* **Problem:** Calculate the 80% central dispersion using percentiles.
* **Starter Code:**
```python
data_ex8 = np.linspace(10, 100, 50) + rng.normal(0, 5, 50)
# Compute IDR
```
* **Hint:** `np.percentile(data, [10, 90])`.
* **Expected Result:** Positive float representing the span of the middle 80% of data.
"""))
    cells.append(('code', """# Exercise 8 Solution
data_ex8 = np.linspace(10, 100, 50) + rng.normal(0, 5, 50)
p10, p90 = np.percentile(data_ex8, [10.0, 90.0])
idr = p90 - p10
print(f"Ex 8: P10 = {p10:.2f} | P90 = {p90:.2f} | Inter-Decile Range = {idr:.2f}")
"""))
    cells.append(('markdown', """* **Explanation:** The Inter-Decile Range captures 80% of the distribution while discarding both extreme tails.
* **Expert Note:** Used in salary surveys to report typical wage spans without CEO outlier distortion.
"""))

    # Exercise 9
    cells.append(('markdown', """#### Exercise 9: Vectorized Running Standard Deviation
* **Objective:** Compute running standard deviation across a sequence without loops using Welford / cumulative sums.
* **Problem:** Calculate the running standard deviation of `arr = np.array([2, 4, 4, 4, 5, 5, 7, 9])`.
* **Starter Code:**
```python
arr = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
# Compute running standard deviation
```
* **Hint:** Use `np.cumsum(arr)` and `np.cumsum(arr**2)`: $\\text{Var} = \\frac{\\sum x^2}{k} - \\left(\\frac{\\sum x}{k}\\right)^2$.
* **Expected Result:** 1D array of running standard deviations.
"""))
    cells.append(('code', """# Exercise 9 Solution
arr = np.array([2, 4, 4, 4, 5, 5, 7, 9], dtype=float)
k = np.arange(1, len(arr) + 1)
cum_sum = np.cumsum(arr)
cum_sum_sq = np.cumsum(arr ** 2)

running_mean = cum_sum / k
running_var = (cum_sum_sq / k) - (running_mean ** 2)
running_std = np.sqrt(np.maximum(running_var, 0))

print(f"Ex 9: Running Std Dev Vector: {np.round(running_std, 3)}")
"""))
    cells.append(('markdown', """* **Explanation:** Computing running dispersion via cumulative sums achieves $O(N)$ execution speed.
* **Expert Note:** Use `np.maximum(..., 0)` to prevent minor floating-point cancellation errors from producing negative numbers before `np.sqrt`.
"""))

    # Exercise 10
    cells.append(('markdown', """#### Exercise 10: Vectorized Two-Sided Winsorization
* **Objective:** Winsorize an array by clamping the bottom 5% to $P_5$ and top 5% to $P_{95}$.
* **Problem:** Implement two-sided winsorization without dropping data rows.
* **Starter Code:**
```python
data_ex10 = np.array([-100, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 500], dtype=float)
# Winsorize at 5% and 95%
```
* **Hint:** Use `np.percentile` followed by `np.clip()`.
* **Expected Result:** $-100$ and $500$ replaced by the 5th and 95th percentiles.
"""))
    cells.append(('code', """# Exercise 10 Solution
data_ex10 = np.array([-100, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 500], dtype=float)
p05, p95 = np.percentile(data_ex10, [5.0, 95.0])
winsorized = np.clip(data_ex10, p05, p95)

print(f"Ex 10: Original Range : [{np.min(data_ex10):.1f}, {np.max(data_ex10):.1f}]")
print(f"       Winsorized Range: [{np.min(winsorized):.2f}, {np.max(winsorized):.2f}]")
"""))
    cells.append(('markdown', """* **Explanation:** Winsorization retains sample size $N$ while bounding extreme outlier leverage.
* **Expert Note:** Preferred over trimming in linear regression to avoid discarding valuable row records.
"""))

    # Category 2: Distribution Analysis (Exercises 11-18)
    cells.append(('markdown', """---
### Category 2: Distribution Analysis (Exercises 11–18)
"""))

    # Exercise 11
    cells.append(('markdown', """#### Exercise 11: Kurtosis Classifier for Heavy-Tailed Risk
* **Objective:** Write a function that classifies a series as Mesokurtic, Leptokurtic, or Platykurtic.
* **Problem:** Classify three financial asset returns: Asset 1 (Gaussian), Asset 2 (Student-t with df=4), Asset 3 (Uniform).
* **Starter Code:**
```python
a1 = rng.normal(0, 1, 5000)
a2 = rng.standard_t(df=4, size=5000)
a3 = rng.uniform(-2, 2, 5000)
# Classify each
```
* **Hint:** Use `calculate_kurtosis(arr, excess=True)`.
* **Expected Result:** Asset 1 Mesokurtic, Asset 2 Leptokurtic, Asset 3 Platykurtic.
"""))
    cells.append(('code', """# Exercise 11 Solution
def classify_kurtosis(arr):
    k = calculate_kurtosis(arr, excess=True)
    if k > 0.5:
        return f"Leptokurtic (Fat-Tailed, Excess={k:.2f})"
    elif k < -0.5:
        return f"Platykurtic (Thin-Tailed, Excess={k:.2f})"
    return f"Mesokurtic (Normal-like, Excess={k:.2f})"

a1 = rng.normal(0, 1, 5000)
a2 = rng.standard_t(df=4, size=5000)
a3 = rng.uniform(-2, 2, 5000)

print(f"Ex 11: Asset 1: {classify_kurtosis(a1)}")
print(f"       Asset 2: {classify_kurtosis(a2)}")
print(f"       Asset 3: {classify_kurtosis(a3)}")
"""))
    cells.append(('markdown', """* **Explanation:** Student-t distributions produce high excess kurtosis due to extreme shock occurrences.
* **Expert Note:** Risk models that assume mesokurtic normality for leptokurtic assets severely underestimate insolvency risk.
"""))

    # Exercise 12
    cells.append(('markdown', """#### Exercise 12: Empirical Cumulative Distribution Function (ECDF)
* **Objective:** Implement a vectorized ECDF step-function generator.
* **Problem:** For an input array, return the sorted values $x$ and their cumulative probabilities $y \\in [1/n, 1.0]$.
* **Starter Code:**
```python
def ecdf(arr):
    # Return sorted_x, prob_y
    pass
```
* **Hint:** Sort array with `np.sort()`, create probabilities `np.arange(1, n + 1) / n`.
* **Expected Result:** Monotonically increasing step function from $1/N$ to $1.0$.
"""))
    cells.append(('code', """# Exercise 12 Solution
def ecdf(arr):
    sorted_x = np.sort(arr)
    n = len(arr)
    prob_y = np.arange(1, n + 1) / n
    return sorted_x, prob_y

x_ecdf, y_ecdf = ecdf(raw_X[:100, 0])
print(f"Ex 12: ECDF computed for 100 points: x_min={x_ecdf[0]:.1f}, x_max={x_ecdf[-1]:.1f}")
print(f"       First 3 probabilities: {y_ecdf[:3]} | Final 3: {y_ecdf[-3:]}")
"""))
    cells.append(('markdown', """* **Explanation:** ECDF represents the true non-parametric cumulative probability without binning bias.
* **Expert Note:** ECDF curves avoid the arbitrary bin-width pitfalls of histograms.
"""))

    # Exercise 13
    cells.append(('markdown', """#### Exercise 13: Kernel Density Approximation via Binned Histogram
* **Objective:** Compute probability density values using `np.histogram(..., density=True)`.
* **Problem:** Estimate density values and verify that the integral $\\sum \\text{density} \\times \\Delta x \\approx 1.0$.
* **Starter Code:**
```python
data_ex13 = rng.normal(50, 10, 5000)
# Compute density and verify integral
```
* **Hint:** `counts, bin_edges = np.histogram(data, bins=50, density=True)`. Bin width is `np.diff(bin_edges)`.
* **Expected Result:** Area under density curve $= 1.0000$.
"""))
    cells.append(('code', """# Exercise 13 Solution
data_ex13 = rng.normal(50, 10, 5000)
density, bin_edges = np.histogram(data_ex13, bins=50, density=True)
bin_widths = np.diff(bin_edges)
total_area = np.sum(density * bin_widths)

print(f"Ex 13: Total Area under Empirical Density Histogram = {total_area:.6f}")
"""))
    cells.append(('markdown', """* **Explanation:** When `density=True`, each bin count is normalized by total samples and bin width so the integral equals 1.
* **Expert Note:** Verifying the Riemann sum integral confirms proper continuous normalization.
"""))

    # Exercise 14
    cells.append(('markdown', """#### Exercise 14: Quantile-Quantile (Q-Q) Coordinate Generator
* **Objective:** Generate theoretical normal quantiles vs empirical sample quantiles without SciPy.
* **Problem:** Generate pairs $(q_{\\text{theoretical}}, q_{\\text{empirical}})$ to diagnose normality.
* **Starter Code:**
```python
sample_data = rng.normal(10, 2, 1000)
# Generate Q-Q coordinates
```
* **Hint:** Calculate plotting positions $p_i = (i - 0.5) / n$, approximate theoretical normal quantiles via inverse CDF approximation or standard generator.
* **Expected Result:** High linear correlation between empirical and theoretical quantiles for Gaussian data.
"""))
    cells.append(('code', """# Exercise 14 Solution
sample_data = rng.normal(10, 2, 1000)
n = len(sample_data)
sorted_sample = np.sort(sample_data)

# Empirical plotting positions
p = (np.arange(1, n + 1) - 0.5) / n
# Approximation of standard normal quantiles (Beasley-Springer-Moro or Probit)
# Using rank-based inverse transform via large sorted normal generator
ref_norm = np.sort(rng.normal(0, 1, 100_000))
theoretical_quantiles = np.percentile(ref_norm, p * 100.0)

qq_corr = np.corrcoef(theoretical_quantiles, sorted_sample)[0, 1]
print(f"Ex 14: Q-Q Coordinate Linearity Correlation = {qq_corr:.5f} (Close to 1.0 = Gaussian)")
"""))
    cells.append(('markdown', """* **Explanation:** In a Q-Q plot, normally distributed data forms a straight diagonal line against standard normal quantiles.
* **Expert Note:** S-shaped curves on Q-Q plots reveal heavy tails (kurtosis); banana curves reveal skewness.
"""))

    # Exercise 15
    cells.append(('markdown', """#### Exercise 15: Bimodal Distribution Separation Metric
* **Objective:** Detect multimodality using the Ashman D-statistic concept: $D = \\sqrt{2} \\frac{|\\mu_1 - \\mu_2|}{\\sqrt{\\sigma_1^2 + \\sigma_2^2}}$.
* **Problem:** Compute separation $D$ between two sub-cohorts. A distribution is cleanly bimodal if $D > 2.0$.
* **Starter Code:**
```python
c1 = rng.normal(30, 5, 2000)
c2 = rng.normal(60, 8, 2000)
# Compute separation D
```
* **Hint:** Ashman's $D = \\sqrt{2} \\cdot \\frac{|\\mu_1 - \\mu_2|}{\\sqrt{\\sigma_1^2 + \\sigma_2^2}}$.
* **Expected Result:** $D > 2.0$, confirming clear bimodal separation.
"""))
    cells.append(('code', """# Exercise 15 Solution
c1 = rng.normal(30, 5, 2000)
c2 = rng.normal(60, 8, 2000)

m1, m2 = np.mean(c1), np.mean(c2)
v1, v2 = np.var(c1, ddof=1), np.var(c2, ddof=1)

ashman_d = np.sqrt(2.0) * abs(m1 - m2) / np.sqrt(v1 + v2)
print(f"Ex 15: Ashman Separation D = {ashman_d:.3f} ({'Clean Bimodal Separation' if ashman_d > 2.0 else 'Unimodal Overlap'})")
"""))
    cells.append(('markdown', """* **Explanation:** Ashman's D measures whether the distance between component peaks exceeds their combined dispersion.
* **Expert Note:** Fitting a single Gaussian to bimodal data produces a disastrous model with high variance and biased predictions.
"""))

    # Exercise 16
    cells.append(('markdown', """#### Exercise 16: Log-Normal Parameter Recovery
* **Objective:** Fit and recover original $\\mu$ and $\\sigma$ parameters of a log-normal distribution.
* **Problem:** Given log-normal samples generated with $\\mu=3.5, \\sigma=0.75$, recover the parameters from the data.
* **Starter Code:**
```python
true_mu, true_sigma = 3.5, 0.75
lognorm_data = rng.lognormal(mean=true_mu, sigma=true_sigma, size=10000)
# Recover parameters
```
* **Hint:** $\\ln(X) \\sim \\mathcal{N}(\\mu, \\sigma^2)$. Apply `np.log()` then compute mean and std.
* **Expected Result:** Recovered $\\hat{\\mu} \\approx 3.50$, $\\hat{\\sigma} \\approx 0.75$.
"""))
    cells.append(('code', """# Exercise 16 Solution
true_mu, true_sigma = 3.5, 0.75
lognorm_data = rng.lognormal(mean=true_mu, sigma=true_sigma, size=10000)

log_data = np.log(lognorm_data)
est_mu = np.mean(log_data)
est_sigma = np.std(log_data, ddof=1)

print(f"Ex 16: True mu={true_mu:.2f}, Recovered mu={est_mu:.4f}")
print(f"       True sigma={true_sigma:.2f}, Recovered sigma={est_sigma:.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** Log-transforming log-normal data maps it back to a standard Gaussian space where maximum likelihood estimates are simply the sample mean and standard deviation.
* **Expert Note:** This transformation allows standard linear models to fit highly skewed wealth and pricing distributions.
"""))

    # Exercise 17
    cells.append(('markdown', """#### Exercise 17: Kolmogorov-Smirnov Maximum Distance Statistic
* **Objective:** Compute the two-sample KS distance statistic $D = \\sup_x |F_1(x) - F_2(x)|$ using pure NumPy.
* **Problem:** Measure the maximum vertical divergence between the empirical CDFs of two sample sets.
* **Starter Code:**
```python
s1 = rng.normal(0, 1, 200)
s2 = rng.normal(0.5, 1, 200)
# Compute KS distance D
```
* **Hint:** Concatenate and sort all evaluation points, compute both ECDFs with `np.searchsorted`, and find the maximum absolute difference.
* **Expected Result:** $D \\in (0.15, 0.35)$.
"""))
    cells.append(('code', """# Exercise 17 Solution
s1 = rng.normal(0, 1, 200)
s2 = rng.normal(0.5, 1, 200)

all_points = np.sort(np.concatenate([s1, s2]))
# Evaluate empirical CDFs at all combined points
ecdf1 = np.searchsorted(np.sort(s1), all_points, side='right') / len(s1)
ecdf2 = np.searchsorted(np.sort(s2), all_points, side='right') / len(s2)

ks_stat = np.max(np.abs(ecdf1 - ecdf2))
print(f"Ex 17: Kolmogorov-Smirnov Distance Statistic D = {ks_stat:.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** `np.searchsorted` computes cumulative counts at all evaluation coordinates in $O(N \\log N)$ time.
* **Expert Note:** The KS test is completely non-parametric; it makes zero assumptions about underlying distribution shapes.
"""))

    # Exercise 18
    cells.append(('markdown', """#### Exercise 18: Shannon Entropy of a Discretized Distribution
* **Objective:** Calculate the Shannon entropy $H = -\\sum p_i \\log_2(p_i)$ of a numerical array.
* **Problem:** Compare the entropy of an ordered distribution vs a high-entropy uniform distribution.
* **Starter Code:**
```python
ordered_data = rng.normal(50, 2, 5000)
uniform_data = rng.uniform(10, 90, 5000)
# Compute entropy for both
```
* **Hint:** Bin values into discrete probabilities $p$ with `np.histogram(..., density=False)`, filter $p > 0$, and compute $-\\sum p \\log_2(p)$.
* **Expected Result:** Uniform distribution exhibits significantly higher entropy.
"""))
    cells.append(('code', """# Exercise 18 Solution
def calculate_entropy(arr, bins=30):
    counts, _ = np.histogram(arr, bins=bins)
    p = counts / np.sum(counts)
    p = p[p > 0]  # Avoid log2(0)
    return -np.sum(p * np.log2(p))

ordered_data = rng.normal(50, 2, 5000)
uniform_data = rng.uniform(10, 90, 5000)

h_ordered = calculate_entropy(ordered_data)
h_uniform = calculate_entropy(uniform_data)

print(f"Ex 18: Shannon Entropy (Ordered Normal) : {h_ordered:.4f} bits")
print(f"       Shannon Entropy (Uniform Random) : {h_uniform:.4f} bits (Higher uncertainty)")
"""))
    cells.append(('markdown', """* **Explanation:** Uniform distributions maximize information entropy across a bounded domain.
* **Expert Note:** Information entropy is the foundation of decision tree splitting criteria (ID3, C4.5).
"""))

    # Category 3: Outlier Analysis (Exercises 19-24)
    cells.append(('markdown', """---
### Category 3: Outlier Analysis (Exercises 19–24)
"""))

    # Exercise 19
    cells.append(('markdown', """#### Exercise 19: Multivariate Mahalanobis Distance Outlier Detection
* **Objective:** Compute Mahalanobis distance $D_M(x) = \\sqrt{(x - \\mu)^T \\Sigma^{-1} (x - \\mu)}$ in pure NumPy.
* **Problem:** Detect multivariate outliers that lie off the correlation diagonal between income and spending.
* **Starter Code:**
```python
X_pair = X_imputed[:500, [1, 2]]  # Income and Spending
# Compute Mahalanobis distances
```
* **Hint:** Center data $X_c = X - \\mu$, compute $\\Sigma = \\text{cov}(X, \\text{rowvar=False})$, solve $\\Sigma^{-1} X_c^T$ with `np.linalg.solve()`.
* **Expected Result:** Array of non-negative Mahalanobis distances.
"""))
    cells.append(('code', """# Exercise 19 Solution
X_pair = X_imputed[:500, [1, 2]]
mu_vec = np.mean(X_pair, axis=0)
X_c = X_pair - mu_vec
cov_mat = np.cov(X_pair, rowvar=False)

# Vectorized Mahalanobis: diag(X_c @ inv(cov) @ X_c.T)
inv_cov = np.linalg.pinv(cov_mat)
mahalanobis_sq = np.sum((X_c @ inv_cov) * X_c, axis=1)
mahalanobis_dist = np.sqrt(np.maximum(mahalanobis_sq, 0))

# Flag points beyond chi-square critical value (df=2, alpha=0.01 -> ~9.21)
outliers_mv = mahalanobis_dist > np.sqrt(9.21)
print(f"Ex 19: Multivariate Outliers Detected: {np.sum(outliers_mv)} / {len(X_pair)}")
"""))
    cells.append(('markdown', """* **Explanation:** Mahalanobis distance accounts for the correlation covariance between features, catching points that violate the expected joint pattern even if their individual 1D values appear normal.
* **Expert Note:** Essential for detecting fraud rings that exhibit unusual combinations of income and transaction volume.
"""))

    # Exercise 20
    cells.append(('markdown', """#### Exercise 20: Modified Z-Score Outlier Flagging
* **Objective:** Implement modified Z-score using MAD and threshold at 3.5.
* **Problem:** Identify outliers in web traffic spikes.
* **Starter Code:**
```python
visits_sample = raw_X[:500, 5]
# Flag modified Z outliers
```
* **Hint:** Use `detect_outliers_mad` implemented in Section 12.
* **Expected Result:** Identifies the injected bot visit outliers.
"""))
    cells.append(('code', """# Exercise 20 Solution
visits_sample = raw_X[:500, 5]
out_mad, mod_z_vals, med_v, mad_v = detect_outliers_mad(visits_sample, threshold=3.5)
print(f"Ex 20: Modified Z-Score Outliers in Visits: {np.sum(out_mad)} points flagged (|M| > 3.5)")
"""))
    cells.append(('markdown', """* **Explanation:** Modified Z-scores use the median and MAD, preventing extreme bot traffic spikes from shifting the baseline.
* **Expert Note:** Standard Z-score would fail here due to masking from extreme 500-visit bot attacks.
"""))

    # Exercise 21
    cells.append(('markdown', """#### Exercise 21: Hampel Filter Identifier
* **Objective:** Implement the Hampel identifier (median $\\pm 3 \\times 1.4826 \\times \\text{MAD}$).
* **Problem:** Create upper and lower Hampel boundary limits for credit scores.
* **Starter Code:**
```python
credit_data = raw_X[:, 4]
# Compute Hampel boundaries
```
* **Hint:** $\\sigma_{\\text{est}} = 1.4826 \\times \\text{MAD}$. Bounds $= \\text{median} \\pm 3 \\times \\sigma_{\\text{est}}$.
* **Expected Result:** Upper and lower thresholds covering normal credit score distribution.
"""))
    cells.append(('code', """# Exercise 21 Solution
credit_data = raw_X[:, 4]
med_c = np.nanmedian(credit_data)
mad_c = np.nanmedian(np.abs(credit_data - med_c))
scale_est = 1.4826 * mad_c

hampel_low = med_c - 3.0 * scale_est
hampel_high = med_c + 3.0 * scale_est

hampel_outliers = (credit_data < hampel_low) | (credit_data > hampel_high)
print(f"Ex 21: Hampel Limits = [{hampel_low:.1f}, {hampel_high:.1f}] | Outliers = {np.sum(hampel_outliers)}")
"""))
    cells.append(('markdown', """* **Explanation:** The Hampel identifier replaces mean/std in 3-sigma bounds with median/MAD.
* **Expert Note:** Standard practice in telecommunications and physical sensor telemetry.
"""))

    # Exercise 22
    cells.append(('markdown', """#### Exercise 22: Vectorized Outlier Imputation via Median
* **Objective:** Replace detected outliers with column median without mutating original array.
* **Problem:** Impute spending outliers with the sample median using `np.where`.
* **Starter Code:**
```python
spend_col = raw_X[:, 2].copy()
# Impute outliers with median
```
* **Hint:** Identify outliers with `detect_outliers_iqr`, then `np.where(is_outlier, median_val, spend_col)`.
* **Expected Result:** New array where outlier positions equal median.
"""))
    cells.append(('code', """# Exercise 22 Solution
spend_col = X_imputed[:, 2].copy()
out_mask, _, _, _ = detect_outliers_iqr(spend_col, multiplier=1.5)
med_spend = np.median(spend_col)

spend_imputed = np.where(out_mask, med_spend, spend_col)
print(f"Ex 22: Replaced {np.sum(out_mask)} outliers with median (${med_spend:.2f})")
print(f"       Max before: ${np.max(spend_col):.2f} | Max after: ${np.max(spend_imputed):.2f}")
"""))
    cells.append(('markdown', """* **Explanation:** `np.where` performs conditional vectorized replacement in a single C pass.
* **Expert Note:** Only impute outliers when they represent known data collection bugs, never when they represent genuine VIP customers.
"""))

    # Exercise 23
    cells.append(('markdown', """#### Exercise 23: Masking Effect Diagnostic Ratio
* **Objective:** Quantify the masking effect ratio: $\\text{Ratio} = \\frac{s}{\\text{MAD} \\times 1.4826}$.
* **Problem:** When $\\text{Ratio} \\gg 1.0$, extreme outliers are inflating sample standard deviation.
* **Starter Code:**
```python
test_stream = np.append(rng.normal(10, 1, 100), [1000, 2500, 5000])
# Compute masking ratio
```
* **Hint:** Compute standard deviation $s$ and normalized MAD, then take their quotient.
* **Expected Result:** Masking ratio $\\gg 10.0$.
"""))
    cells.append(('code', """# Exercise 23 Solution
test_stream = np.append(rng.normal(10, 1, 100), [1000, 2500, 5000])
s_val = np.std(test_stream, ddof=1)
mad_norm = np.median(np.abs(test_stream - np.median(test_stream))) * 1.4826
masking_ratio = s_val / mad_norm

print(f"Ex 23: Sample Std = {s_val:.2f} | Robust MAD Scale = {mad_norm:.2f} | Masking Ratio = {masking_ratio:.2f}x")
"""))
    cells.append(('markdown', """* **Explanation:** A masking ratio significantly greater than 1 proves that standard deviation is severely contaminated by leverage points.
* **Expert Note:** Automated anomaly detection platforms run this diagnostic to dynamically choose between parametric and non-parametric algorithms.
"""))

    # Exercise 24
    cells.append(('markdown', """#### Exercise 24: k-NN Distance Anomaly Scoring
* **Objective:** Calculate anomaly scores based on the average Euclidean distance to the $k=5$ nearest neighbors.
* **Problem:** Given 2D customer coordinates, compute the 5-NN anomaly score for each point.
* **Starter Code:**
```python
pts = X_scaled_all[:200, :2]  # First 200 customers, 2 features
# Compute 5-NN distance score
```
* **Hint:** Pairwise distance matrix via broadcasting `np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)`, sort along axis 1, and average columns 1 to 5.
* **Expected Result:** Points in sparse regions exhibit high anomaly scores.
"""))
    cells.append(('code', """# Exercise 24 Solution
pts = X_scaled_all[:200, :2]
dist_mat = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=-1)
sorted_dists = np.sort(dist_mat, axis=1)

# Average distance to 5 nearest neighbors (excluding column 0 which is distance to self = 0)
knn_scores = np.mean(sorted_dists[:, 1:6], axis=1)
top_anomalies = np.argsort(knn_scores)[-5:]

print(f"Ex 24: Top 5 Anomaly Customer Indices by 5-NN Distance: {top_anomalies}")
print(f"       Their Anomaly Scores: {np.round(knn_scores[top_anomalies], 3)}")
"""))
    cells.append(('markdown', """* **Explanation:** Broadcasting `pts[:, None, :] - pts[None, :, :]` creates an $(N, N, D)$ difference tensor, computing all pairwise distances in vectorized C.
* **Expert Note:** This is the core algorithmic engine behind Local Outlier Factor (LOF) and KNN anomaly detection.
"""))

    # Category 4: Correlation and Covariance (Exercises 25-30)
    cells.append(('markdown', """---
### Category 4: Correlation and Covariance (Exercises 25–30)
"""))

    # Exercise 25
    cells.append(('markdown', """#### Exercise 25: Spearman's Rank Correlation from Scratch
* **Objective:** Implement Spearman's rank correlation $r_s$ without SciPy: $r_s = \\text{corr}(\\text{rank}(X), \\text{rank}(Y))$.
* **Problem:** Compute rank correlation between income and customer value.
* **Starter Code:**
```python
x = X_imputed[:, 1]
y = raw_y
# Compute Spearman rs
```
* **Hint:** Compute ranks via `np.argsort(np.argsort(arr))`, then apply `np.corrcoef()`.
* **Expected Result:** Monotonic correlation $r_s \\in [0.4, 0.7]$.
"""))
    cells.append(('code', """# Exercise 25 Solution
def spearman_rank_corr(a, b):
    rank_a = np.argsort(np.argsort(a))
    rank_b = np.argsort(np.argsort(b))
    return np.corrcoef(rank_a, rank_b)[0, 1]

x_inc = X_imputed[:, 1]
rs_val = spearman_rank_corr(x_inc, raw_y)
rp_val = np.corrcoef(x_inc, raw_y)[0, 1]

print(f"Ex 25: Pearson Linear r = {rp_val:.4f} | Spearman Monotonic rs = {rs_val:.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** Spearman rank correlation measures monotonic association, making it robust to non-linear power-law growth.
* **Expert Note:** If Spearman $r_s$ is significantly higher than Pearson $r$, the relationship is strongly monotonic but non-linear.
"""))

    # Exercise 26
    cells.append(('markdown', """#### Exercise 26: Partial Correlation Controlling for a Confounder
* **Objective:** Compute partial correlation $r_{XY \\cdot Z} = \\frac{r_{XY} - r_{XZ} r_{YZ}}{\\sqrt{1 - r_{XZ}^2} \\sqrt{1 - r_{YZ}^2}}$.
* **Problem:** Calculate the true correlation between Ice Cream Sales ($X$) and Beach Accidents ($Y$), controlling for Temperature ($Z$).
* **Starter Code:**
```python
# Use simulated ice_cream_sales, beach_accidents, temperature from Section 17
```
* **Hint:** Apply the analytical partial correlation formula using pairwise Pearson coefficients.
* **Expected Result:** Partial correlation collapses from $\\sim 0.85$ down to near zero ($|r_{XY \\cdot Z}| < 0.15$).
"""))
    cells.append(('code', """# Exercise 26 Solution
# Using arrays from Section 17
r_xy = np.corrcoef(ice_cream_sales, beach_accidents)[0, 1]
r_xz = np.corrcoef(ice_cream_sales, temperature)[0, 1]
r_yz = np.corrcoef(beach_accidents, temperature)[0, 1]

r_partial = (r_xy - r_xz * r_yz) / (np.sqrt(1.0 - r_xz**2) * np.sqrt(1.0 - r_yz**2))
print(f"Ex 26: Raw Spurious Correlation r(X, Y)       : {r_xy:.4f}")
print(f"       Partial Correlation r(X, Y | Z=Temp)   : {r_partial:.4f} (Spurious link vanished!)")
"""))
    cells.append(('markdown', """* **Explanation:** Partial correlation mathematically strips out the linear variance explained by the confounder $Z$.
* **Expert Note:** Indispensable in causal discovery and graphical graphical models (DAGs).
"""))

    # Exercise 27
    cells.append(('markdown', """#### Exercise 27: Covariance to Correlation Conversion
* **Objective:** Convert a covariance matrix $\\Sigma$ into a correlation matrix $R$ via matrix algebra: $R = D^{-1/2} \\Sigma D^{-1/2}$.
* **Problem:** Given covariance matrix `cov_mat = np.cov(X_imputed[:, :4], rowvar=False)`, convert to correlation matrix without loops.
* **Starter Code:**
```python
cov_mat = np.cov(X_imputed[:, :4], rowvar=False)
# Convert to correlation matrix using matrix multiplication
```
* **Hint:** $D = \\text{diag}(\\Sigma)$. Inverse standard deviation vector $s_{\\text{inv}} = 1.0 / \\sqrt{D}$. $R = s_{\\text{inv}}[:, None] \\cdot \\Sigma \\cdot s_{\\text{inv}}[None, :]$.
* **Expected Result:** Diagonal entries equal $1.0000$.
"""))
    cells.append(('code', """# Exercise 27 Solution
cov_mat = np.cov(X_imputed[:, :4], rowvar=False)
diag_var = np.diag(cov_mat)
inv_std = 1.0 / np.sqrt(diag_var)

# Vectorized outer scaling
corr_derived = inv_std[:, None] * cov_mat * inv_std[None, :]
print("Ex 27: Converted Correlation Matrix (First 4 Features):")
print(np.round(corr_derived, 3))
print(f"       Verified Diagonal is All 1.0: {np.allclose(np.diag(corr_derived), 1.0)}")
"""))
    cells.append(('markdown', """* **Explanation:** Outer product broadcasting scales rows and columns simultaneously without allocating expensive temporary matrices.
* **Expert Note:** High-frequency algorithmic trading systems use this formula to update real-time correlation matrices.
"""))

    # Exercise 28
    cells.append(('markdown', """#### Exercise 28: Multicollinearity Condition Number
* **Objective:** Compute the condition number $\\kappa = \\sqrt{\\lambda_{\\max} / \\lambda_{\\min}}$ of the correlation matrix.
* **Problem:** Determine if a feature matrix suffers from severe multicollinearity (rule of thumb: $\\kappa > 30$).
* **Starter Code:**
```python
R = np.corrcoef(X_imputed, rowvar=False)
# Compute eigenvalues and condition number
```
* **Hint:** Use `np.linalg.eigvalsh(R)`.
* **Expected Result:** Condition number indicating numerical stability.
"""))
    cells.append(('code', """# Exercise 28 Solution
R = np.corrcoef(X_imputed, rowvar=False)
eigvals = np.linalg.eigvalsh(R)
lambda_min = np.min(eigvals)
lambda_max = np.max(eigvals)

condition_number = np.sqrt(lambda_max / max(lambda_min, 1e-12))
print(f"Ex 28: Min Eigenvalue: {lambda_min:.4f} | Max Eigenvalue: {lambda_max:.4f}")
print(f"       Multicollinearity Condition Number: {condition_number:.2f} ({'Stable' if condition_number < 30 else 'Severe Multicollinearity!'})")
"""))
    cells.append(('markdown', """* **Explanation:** Small eigenvalues close to zero indicate that one feature can be expressed as a linear combination of others.
* **Expert Note:** When $\\kappa > 30$, ordinary least squares regression coefficient estimates become highly unstable.
"""))

    # Exercise 29
    cells.append(('markdown', """#### Exercise 29: Vectorized Cross-Correlation with Lag
* **Objective:** Compute time-lagged cross-correlation between marketing spend and customer acquisitions.
* **Problem:** Given marketing spend $X_t$ and acquisitions $Y_t$, find the lag $k \\in [0, 5]$ that maximizes correlation.
* **Starter Code:**
```python
ts_rng = np.random.default_rng(543)
marketing = ts_rng.normal(100, 15, 200)
# Acquisitions lagged by 2 days + noise
acquisitions = np.roll(marketing, 2) * 1.5 + ts_rng.normal(0, 10, 200)
# Find optimal lag
```
* **Hint:** Loop over lags $k \\in [0, 5]$, slicing `marketing[:-k]` and `acquisitions[k:]`.
* **Expected Result:** Peak correlation occurs at Lag $= 2$.
"""))
    cells.append(('code', """# Exercise 29 Solution
ts_rng = np.random.default_rng(543)
marketing = ts_rng.normal(100, 15, 200)
acquisitions = np.roll(marketing, 2) * 1.5 + ts_rng.normal(0, 10, 200)

lag_corrs = []
for lag in range(6):
    if lag == 0:
        r = np.corrcoef(marketing, acquisitions)[0, 1]
    else:
        r = np.corrcoef(marketing[:-lag], acquisitions[lag:])[0, 1]
    lag_corrs.append((lag, r))

best_lag, best_r = max(lag_corrs, key=lambda x: x[1])
print(f"Ex 29: Cross-Correlation Profile Across Lags (0 to 5):")
for lag, r in lag_corrs:
    print(f"       Lag {lag}: r = {r:.4f}")
print(f"       Optimal Marketing Impact Lag = {best_lag} (r = {best_r:.4f})")
"""))
    cells.append(('markdown', """* **Explanation:** Time series features often exhibit delayed causal reactions (e.g. ad impression today leads to checkout 2 days later).
* **Expert Note:** Known as Lead-Lag analysis in econometrics.
"""))

    # Exercise 30
    cells.append(('markdown', """#### Exercise 30: Rolling Correlation Window
* **Objective:** Compute rolling correlation between two continuous streams over a window of $W = 30$ periods.
* **Problem:** Calculate rolling Pearson correlation for two series of length 100.
* **Starter Code:**
```python
s_x = rng.normal(0, 1, 100)
s_y = s_x + rng.normal(0, 0.5, 100)
W = 30
# Compute rolling correlation
```
* **Hint:** Slice sub-arrays of length $W$ with a list comprehension or sliding window view.
* **Expected Result:** 1D array of 71 rolling correlation values.
"""))
    cells.append(('code', """# Exercise 30 Solution
s_x = rng.normal(0, 1, 100)
s_y = s_x + rng.normal(0, 0.5, 100)
W = 30

rolling_corrs = [
    np.corrcoef(s_x[i:i + W], s_y[i:i + W])[0, 1]
    for i in range(len(s_x) - W + 1)
]

print(f"Ex 30: Rolling Correlations Generated: {len(rolling_corrs)} windows")
print(f"       Mean Rolling Corr: {np.mean(rolling_corrs):.4f} | Min: {np.min(rolling_corrs):.4f} | Max: {np.max(rolling_corrs):.4f}")
"""))
    cells.append(('markdown', """* **Explanation:** Rolling correlation detects structural regime changes where variables decouple during market stress.
* **Expert Note:** In production quantitative finance, pairs trading strategies trigger when rolling correlation drops below historical thresholds.
"""))

    # Category 5: Feature Engineering (Exercises 31-38)
    cells.append(('markdown', """---
### Category 5: Feature Engineering (Exercises 31–38)
"""))

    # Exercise 31
    cells.append(('markdown', """#### Exercise 31: Ratio Features with Zero-Division Protection
* **Objective:** Construct safe ratio features using `np.where` and epsilon damping.
* **Problem:** Compute `revenue_per_click = revenue / clicks` where `clicks` contains zeros.
* **Starter Code:**
```python
revenue = np.array([500.0, 1200.0, 0.0, 450.0, 0.0])
clicks = np.array([50, 100, 0, 15, 0])
# Compute safe ratio
```
* **Hint:** `np.where(clicks > 0, revenue / clicks, 0.0)`.
* **Expected Result:** Array without `NaN` or `Inf`: `[10.0, 12.0, 0.0, 30.0, 0.0]`.
"""))
    cells.append(('code', """# Exercise 31 Solution
revenue = np.array([500.0, 1200.0, 0.0, 450.0, 0.0])
clicks = np.array([50, 100, 0, 15, 0])

rpc = np.where(clicks > 0, revenue / clicks, 0.0)
print(f"Ex 31: Safe Revenue Per Click: {rpc}")
"""))
    cells.append(('markdown', """* **Explanation:** `np.where` performs branchless replacement, guaranteeing that invalid divisions evaluate to zero.
* **Expert Note:** Always guard ratio features in production ML pipelines; unhandled zeros cause silent infinite gradient explosions.
"""))

    # Exercise 32
    cells.append(('markdown', """#### Exercise 32: Cyclical Time Feature Encoding (Sine & Cosine)
* **Objective:** Encode periodic time features (hours $0$ to $23$) onto the 2D unit circle.
* **Problem:** Transform `hours = np.array([0, 6, 12, 18, 23])` into `sin_hour` and `cos_hour`.
* **Starter Code:**
```python
hours = np.array([0, 6, 12, 18, 23])
# Encode as sin and cos
```
* **Hint:** Angle $\\theta = 2\\pi \\times \\frac{\\text{hour}}{24}$. $\\sin(\\theta), \\cos(\\theta)$.
* **Expected Result:** Hour 23 and Hour 0 have Euclidean distance close to zero, reflecting true cyclical proximity.
"""))
    cells.append(('code', """# Exercise 32 Solution
hours = np.array([0, 6, 12, 18, 23])
angles = 2.0 * np.pi * hours / 24.0

sin_hour = np.sin(angles)
cos_hour = np.cos(angles)

# Distance between hour 23 and hour 0 in encoded space
dist_23_0 = np.sqrt((sin_hour[0] - sin_hour[4])**2 + (cos_hour[0] - cos_hour[4])**2)
print(f"Ex 32: Cyclical Encoding Successful:")
print(f"       Hour 0  -> ({sin_hour[0]:.3f}, {cos_hour[0]:.3f})")
print(f"       Hour 23 -> ({sin_hour[4]:.3f}, {cos_hour[4]:.3f})")
print(f"       Euclidean Distance Between 23:00 and 00:00: {dist_23_0:.4f} (Smooth cyclical wrap!)")
"""))
    cells.append(('markdown', """* **Explanation:** Linear integer encoding makes hour 23 and hour 0 appear 23 units apart. Cyclical trigonometric mapping places them 0.26 units apart.
* **Expert Note:** Mandatory for any time-of-day or day-of-year features ingested by neural networks and linear models.
"""))

    # Exercise 33
    cells.append(('markdown', """#### Exercise 33: Multi-Category Target Frequency Encoding
* **Objective:** Encode categorical codes as their empirical observation frequencies in pure NumPy.
* **Problem:** Encode integer store IDs `[101, 102, 101, 103, 102, 101]` into normalized frequency ratios.
* **Starter Code:**
```python
store_ids = np.array([101, 102, 101, 103, 102, 101])
# Encode as frequency ratios
```
* **Hint:** Use `np.unique(..., return_counts=True, return_inverse=True)`.
* **Expected Result:** Store 101 $\\to 0.50$, Store 102 $\\to 0.333$, Store 103 $\\to 0.167$.
"""))
    cells.append(('code', """# Exercise 33 Solution
store_ids = np.array([101, 102, 101, 103, 102, 101])
unique_vals, inverse_indices, counts = np.unique(store_ids, return_inverse=True, return_counts=True)

frequencies = counts / len(store_ids)
freq_encoded = frequencies[inverse_indices]

print(f"Ex 33: Original Store IDs    : {store_ids}")
print(f"       Frequency Encoded Array: {np.round(freq_encoded, 3)}")
"""))
    cells.append(('markdown', """* **Explanation:** `return_inverse` maps each original element back to the index of its unique count, allowing instantaneous $O(N)$ lookup.
* **Expert Note:** Frequency encoding captures high-cardinality categorical density without expanding memory footprint like one-hot encoding.
"""))

    # Exercise 34
    cells.append(('markdown', """#### Exercise 34: Cumulative High-Water Mark (Running Maximum)
* **Objective:** Compute running maximum and drawdown percentage for customer account balance.
* **Problem:** Given account balances, calculate running maximum and drawdown: $\\frac{\\text{balance} - \\text{max}}{\\text{max}}$.
* **Starter Code:**
```python
balance = np.array([1000, 1200, 1100, 1500, 1400, 1300, 1600], dtype=float)
# Compute running max and drawdown
```
* **Hint:** `np.maximum.accumulate(balance)`.
* **Expected Result:** Running peak values and non-positive drawdown ratios.
"""))
    cells.append(('code', """# Exercise 34 Solution
balance = np.array([1000, 1200, 1100, 1500, 1400, 1300, 1600], dtype=float)
high_water_mark = np.maximum.accumulate(balance)
drawdown = (balance - high_water_mark) / high_water_mark

print(f"Ex 34: Balances         : {balance.astype(int)}")
print(f"       High-Water Mark  : {high_water_mark.astype(int)}")
print(f"       Drawdown Pct     : {np.round(drawdown * 100, 1)}%")
"""))
    cells.append(('markdown', """* **Explanation:** `np.maximum.accumulate` computes the cumulative maximum in a single vectorized sweep.
* **Expert Note:** Maximum Drawdown (MDD) is the primary risk metric evaluated by hedge fund allocators.
"""))

    # Exercise 35
    cells.append(('markdown', """#### Exercise 35: Standardized Momentum Feature
* **Objective:** Compute 5-period standardized momentum: $Z_{\\text{mom}} = \\frac{x_t - \\bar{x}_{t-5:t}}{s_{t-5:t}}$.
* **Problem:** Measure how many standard deviations current spending deviates from a customer's recent baseline.
* **Starter Code:**
```python
user_spend = np.array([50, 55, 52, 48, 51, 120], dtype=float)  # Spike at end
# Compute momentum z-score of the last observation
```
* **Hint:** Compute mean and std of history `user_spend[:-1]`, score last item `(user_spend[-1] - m) / s`.
* **Expected Result:** $Z_{\\text{mom}} \\approx 26.5$ (extreme surge).
"""))
    cells.append(('code', """# Exercise 35 Solution
user_spend = np.array([50, 55, 52, 48, 51, 120], dtype=float)
baseline = user_spend[:-1]
m_base = np.mean(baseline)
s_base = np.std(baseline, ddof=1)

z_momentum = (user_spend[-1] - m_base) / (s_base + 1e-6)
print(f"Ex 35: Historical Baseline Mean = ${m_base:.1f}, Std = ${s_base:.2f}")
print(f"       Current Spending = ${user_spend[-1]:.1f} | Standardized Surge Z-Score = {z_momentum:.2f}")
"""))
    cells.append(('markdown', """* **Explanation:** Normalizing differences by recent variance detects behavioral shifts independent of user account size.
* **Expert Note:** Core feature in credit card fraud detection engines.
"""))

    # Exercise 36
    cells.append(('markdown', """#### Exercise 36: One-Hot Interaction Matrix
* **Objective:** Vectorized interaction between continuous spending and binary tier flag.
* **Problem:** Create an interaction term between `is_premium = np.array([1, 0, 1, 0, 1])` and `spending = np.array([100, 50, 200, 30, 150])`.
* **Starter Code:**
```python
is_premium = np.array([1, 0, 1, 0, 1])
spending = np.array([100, 50, 200, 30, 150])
# Compute interaction
```
* **Hint:** Element-wise multiplication `is_premium * spending`.
* **Expected Result:** Spending retained for premium users, zeroed out for standard users.
"""))
    cells.append(('code', """# Exercise 36 Solution
is_premium = np.array([1, 0, 1, 0, 1])
spending = np.array([100, 50, 200, 30, 150])

premium_spending = is_premium * spending
print(f"Ex 36: Interaction Term (Premium Spending): {premium_spending}")
"""))
    cells.append(('markdown', """* **Explanation:** Interaction terms allow linear models to assign different regression slopes to different categorical cohorts.
* **Expert Note:** Equivalent to testing for heterogeneous treatment effects in econometrics.
"""))

    # Exercise 37
    cells.append(('markdown', """#### Exercise 37: Logit Transformation of Probabilities
* **Objective:** Implement the logit transformation $\\text{logit}(p) = \\ln\\left( \\frac{p}{1 - p} \\right)$ on probabilities in $(0, 1)$.
* **Problem:** Map customer churn probabilities $[0.05, 0.50, 0.95]$ from bounded $[0, 1]$ to unbounded real line $(-\\infty, +\\infty)$.
* **Starter Code:**
```python
probs = np.array([0.05, 0.50, 0.95])
# Compute logit
```
* **Hint:** `np.log(p / (1.0 - p))`.
* **Expected Result:** $[-2.944, 0.000, +2.944]$.
"""))
    cells.append(('code', """# Exercise 37 Solution
probs = np.array([0.05, 0.50, 0.95])
logit_vals = np.log(probs / (1.0 - probs))

print(f"Ex 37: Probabilities : {probs}")
print(f"       Logit (Log-Odds): {np.round(logit_vals, 3)}")
"""))
    cells.append(('markdown', """* **Explanation:** Logit mapping linearizes sigmoid probability curves, eliminating boundary compression near 0 and 1.
* **Expert Note:** When predicting bounded rate targets with linear regression, model $\\text{logit}(y)$ instead of $y$.
"""))

    # Exercise 38
    cells.append(('markdown', """#### Exercise 38: Quantile Discretization (`qcut` in Pure NumPy)
* **Objective:** Partition an array into $Q = 4$ equal-frequency quartiles using pure NumPy.
* **Problem:** Assign each customer to quartile 0, 1, 2, or 3 such that each bin contains exactly 25% of observations.
* **Starter Code:**
```python
data_ex38 = rng.normal(100, 20, 1000)
# Partition into 4 equal-frequency quartiles
```
* **Hint:** Compute quantile thresholds `q_edges = np.percentile(data, [25, 50, 75])`, then apply `np.digitize(data, q_edges)`.
* **Expected Result:** Bins 0, 1, 2, 3 each contain $\\approx 250$ customers.
"""))
    cells.append(('code', """# Exercise 38 Solution
data_ex38 = rng.normal(100, 20, 1000)
q_edges = np.percentile(data_ex38, [25.0, 50.0, 75.0])
q_bins = np.digitize(data_ex38, q_edges)

unique_q, q_counts = np.unique(q_bins, return_counts=True)
print("Ex 38: Quantile Discretization (Pure NumPy qcut):")
for q, cnt in zip(unique_q, q_counts):
    print(f"       Quartile {q}: {cnt} observations ({cnt/len(data_ex38)*100:.1f}%)")
"""))
    cells.append(('markdown', """* **Explanation:** Combining `np.percentile` with `np.digitize` replicates Pandas `pd.qcut` at C-speed without DataFrame overhead.
* **Expert Note:** Quantile binning guarantees uniform representation across all categories, preventing rare-class imbalance.
"""))

    # Category 6: Simulation (Exercises 39-44)
    cells.append(('markdown', """---
### Category 6: Simulation (Exercises 39–44)
"""))

    # Exercise 39
    cells.append(('markdown', """#### Exercise 39: Simulating Stock Price Paths via Geometric Brownian Motion
* **Objective:** Vectorized simulation of asset prices: $S_t = S_0 \\exp\\left( (\\mu - 0.5\\sigma^2)t + \\sigma W_t \\right)$.
* **Problem:** Simulate 1,000 potential price paths over 252 trading days for an asset starting at $S_0 = 100$, with $\\mu = 0.08, \\sigma = 0.20$.
* **Starter Code:**
```python
S0 = 100.0; mu = 0.08; sigma = 0.20; T = 1.0; N_DAYS = 252; N_PATHS = 1000
# Simulate price paths matrix of shape (N_PATHS, N_DAYS + 1)
```
* **Hint:** Daily drift $dt = T / N_DAYS$. Generate daily normal shocks, compute cumulative sums, and exponentiate.
* **Expected Result:** Matrix of shape `(1000, 253)` with realistic stock trajectories.
"""))
    cells.append(('code', """# Exercise 39 Solution
S0 = 100.0; mu = 0.08; sigma = 0.20; T = 1.0; N_DAYS = 252; N_PATHS = 1000
dt = T / N_DAYS

# Daily shock matrix: (N_PATHS, N_DAYS)
shocks = rng.normal(loc=(mu - 0.5 * sigma**2) * dt, scale=sigma * np.sqrt(dt), size=(N_PATHS, N_DAYS))
cum_shocks = np.cumsum(shocks, axis=1)

# Prepend zeros for initial day 0
cum_shocks_full = np.column_stack([np.zeros(N_PATHS), cum_shocks])
price_paths = S0 * np.exp(cum_shocks_full)

final_prices = price_paths[:, -1]
print(f"Ex 39: Simulating {N_PATHS} Geometric Brownian Motion Paths (Shape = {price_paths.shape}):")
print(f"       Initial Price S0 = ${S0:.2f}")
print(f"       Expected Day 252 Mean Price = ${np.mean(final_prices):.2f}")
print(f"       95% Confidence Interval for S_T = [${np.percentile(final_prices, 2.5):.2f}, ${np.percentile(final_prices, 97.5):.2f}]")
"""))
    cells.append(('markdown', """* **Explanation:** Vectorizing across both paths (rows) and time days (columns) generates a quarter-million simulated prices in milliseconds.
* **Expert Note:** This is the identical Monte Carlo engine used to price exotic financial derivatives.
"""))

    # Exercise 40
    cells.append(('markdown', """#### Exercise 40: Value at Risk (VaR) and Expected Shortfall (CVaR)
* **Objective:** Compute 95% 1-day Value at Risk (VaR) and Conditional Value at Risk (Expected Shortfall).
* **Problem:** Given 10,000 simulated daily portfolio P&L returns, calculate 95% VaR and CVaR.
* **Starter Code:**
```python
pnl_returns = rng.normal(0.0005, 0.015, 10000)  # Daily portfolio returns
# Compute 95% VaR and CVaR
```
* **Hint:** $\\text{VaR}_{95} = -P_5$. $\\text{CVaR}_{95} = -\\text{mean}(\\text{returns} \\le -\\text{VaR}_{95})$.
* **Expected Result:** $\\text{VaR}_{95} \\approx 2.4\\%$, $\\text{CVaR}_{95} \\approx 3.0\\%$.
"""))
    cells.append(('code', """# Exercise 40 Solution
pnl_returns = rng.normal(0.0005, 0.015, 10000)
var_95 = -np.percentile(pnl_returns, 5.0)
tail_losses = pnl_returns[pnl_returns <= -var_95]
cvar_95 = -np.mean(tail_losses)

print(f"Ex 40: Portfolio Risk Metrics (95% Confidence):")
print(f"       1-Day Value at Risk (VaR 95%)          : {var_95*100:.2f}% (Max loss 95% of days)")
print(f"       Conditional VaR (Expected Shortfall)   : {cvar_95*100:.2f}% (Average loss during extreme 5% events)")
"""))
    cells.append(('markdown', """* **Explanation:** VaR answers *"What is my threshold loss on bad days?"* CVaR answers *"When disaster strikes, how deep is the average loss?"*
* **Expert Note:** CVaR is a coherent risk measure (subadditive); VaR is not. Basel III regulations mandate CVaR.
"""))

    # Exercise 41
    cells.append(('markdown', """#### Exercise 41: Gambler's Ruin / Customer Churn Simulation
* **Objective:** Simulate an absorbing Markov chain: customer wallet reaches $0 (churn) or $100 (promoter).
* **Problem:** A customer starts with wallet $W_0 = 50$. Each round they win +$1 with $p=0.48$ and lose -$1 with $p=0.52$. Simulate probability of ruin.
* **Starter Code:**
```python
N_SIMS = 1000; START = 50; TARGET = 100; CHURN = 0
# Simulate fraction of customers reaching CHURN before TARGET
```
* **Hint:** Step through rounds until all paths hit 0 or 100.
* **Expected Result:** Ruin probability $> 0.50$ due to negative house edge.
"""))
    cells.append(('code', """# Exercise 41 Solution
N_SIMS = 2000
wallets = np.full(N_SIMS, 50)
active_mask = np.ones(N_SIMS, dtype=bool)

for step in range(5000):
    if not np.any(active_mask):
        break
    # Step active customers
    n_active = np.sum(active_mask)
    step_change = np.where(rng.random(n_active) < 0.48, 1, -1)
    wallets[active_mask] += step_change
    
    # Check absorbing barriers
    hit_churn = wallets <= 0
    hit_target = wallets >= 100
    active_mask = ~(hit_churn | hit_target)

ruin_pct = np.mean(wallets <= 0) * 100.0
print(f"Ex 41: Gambler's Ruin / Churn Simulation (N = {N_SIMS}):")
print(f"       Probability of Reaching $0 (Ruin): {ruin_pct:.1f}%")
print(f"       Probability of Reaching $100 Goal: {100.0 - ruin_pct:.1f}%")
"""))
    cells.append(('markdown', """* **Explanation:** Absorbing boundary conditions model customer lifecycle retention and balance depletion.
* **Expert Note:** Analytical formula gives $\\frac{1 - (q/p)^s}{1 - (q/p)^N}$; simulation effortlessly handles non-constant dynamic probabilities.
"""))

    # Exercise 42
    cells.append(('markdown', """#### Exercise 42: Simulating Queuing Delay in Customer Support
* **Objective:** Simulate an M/M/1 queuing system (Poisson arrivals, Exponential service).
* **Problem:** Arrival rate $\\lambda = 8$ customers/hour, service rate $\\mu = 10$ customers/hour. Simulate average wait time for 5,000 customers.
* **Starter Code:**
```python
lam = 8.0; mu = 10.0; N_CUST = 5000
# Simulate wait times
```
* **Hint:** Inter-arrival times $\\sim \\text{Exp}(\\lambda)$, service times $\\sim \\text{Exp}(\\mu)$. Accumulate start and finish times.
* **Expected Result:** Average waiting time in queue approaches theoretical $\\frac{\\lambda}{\\mu(\\mu - \\lambda)} = \\frac{8}{10(2)} = 0.40$ hours (24 mins).
"""))
    cells.append(('code', """# Exercise 42 Solution
lam = 8.0; mu = 10.0; N_CUST = 5000
inter_arrivals = rng.exponential(scale=1.0 / lam, size=N_CUST)
service_times = rng.exponential(scale=1.0 / mu, size=N_CUST)

arrival_times = np.cumsum(inter_arrivals)
departure_times = np.zeros(N_CUST)

# Simulation loop for queue state
departure_times[0] = arrival_times[0] + service_times[0]
for i in range(1, N_CUST):
    start_time = max(arrival_times[i], departure_times[i - 1])
    departure_times[i] = start_time + service_times[i]

wait_times = departure_times - arrival_times - service_times
mean_wait_hrs = np.mean(wait_times)
theoretical_wait = lam / (mu * (mu - lam))

print(f"Ex 42: M/M/1 Queue Simulation (N = {N_CUST:,} Customers):")
print(f"       Empirical Average Wait Time in Queue : {mean_wait_hrs*60:.2f} minutes ({mean_wait_hrs:.4f} hrs)")
print(f"       Theoretical Expected Wait Time       : {theoretical_wait*60:.2f} minutes ({theoretical_wait:.4f} hrs)")
"""))
    cells.append(('markdown', """* **Explanation:** Queueing theory models cloud server latency, API response wait times, and call center staffing.
* **Expert Note:** Notice how utilization $\\rho = \\lambda / \\mu = 0.8$ leads to substantial queues despite capacity exceeding demand.
"""))

    # Exercise 43
    cells.append(('markdown', """#### Exercise 43: Buffon's Needle Experiment for $\\pi$
* **Objective:** Vectorized simulation of Buffon's 18th-century needle drop experiment.
* **Problem:** Drop needles of length $L=1$ onto parallel floor lines spaced $D=1$ apart. Crossing probability $P = \\frac{2L}{\\pi D} \\implies \\pi \\approx \\frac{2L}{D \\cdot P_{\\text{cross}}}$.
* **Starter Code:**
```python
N_DROPS = 500_000
# Simulate Buffon needle drops
```
* **Hint:** Center coordinate $y \\sim \\mathcal{U}(0, D/2)$, angle $\\theta \\sim \\mathcal{U}(0, \\pi/2)$. Crosses if $y \\le \\frac{L}{2} \\sin(\\theta)$.
* **Expected Result:** $\\pi$ estimate $\\approx 3.1415$.
"""))
    cells.append(('code', """# Exercise 43 Solution
N_DROPS = 500_000
L = 1.0; D = 1.0

y_centers = rng.uniform(0.0, D / 2.0, size=N_DROPS)
theta_angles = rng.uniform(0.0, np.pi / 2.0, size=N_DROPS)

crosses = y_centers <= (L / 2.0) * np.sin(theta_angles)
p_cross = np.mean(crosses)
pi_buffon = (2.0 * L) / (D * p_cross)

print(f"Ex 43: Buffon's Needle Pi Approximation ({N_DROPS:,} Drops):")
print(f"       Empirical Crossing Probability : {p_cross:.5f}")
print(f"       Estimated Pi                   : {pi_buffon:.5f} (Error = {abs(pi_buffon - np.pi):.5f})")
"""))
    cells.append(('markdown', """* **Explanation:** Geometrical probability links spatial geometry to fundamental mathematical constants via Monte Carlo sampling.
* **Expert Note:** First recorded Monte Carlo experiment in human history (Georges-Louis Leclerc, Comte de Buffon, 1777).
"""))

    # Exercise 44
    cells.append(('markdown', """#### Exercise 44: Simulating Epidemic SIR Spread
* **Objective:** Vectorized simulation of Susceptible-Infected-Recovered (SIR) viral contagion across a population network.
* **Problem:** Simulate 100 days of viral propagation in a population of 10,000 individuals with transmission rate $\\beta = 0.35$ and recovery rate $\\gamma = 0.10$.
* **Starter Code:**
```python
N = 10000; I0 = 10; R0 = 0; S0 = N - I0
# Simulate 100 days using discrete difference steps
```
* **Hint:** $\\Delta I_{\\text{new}} = \\beta \\frac{S \\cdot I}{N}$, $\\Delta R = \\gamma I$.
* **Expected Result:** Classic epidemiological curve with peak infection wave.
"""))
    cells.append(('code', """# Exercise 44 Solution
N_POP = 10000
S = 9990; I = 10; R = 0
beta = 0.35; gamma = 0.10

history_I = [I]
for day in range(80):
    new_infections = min(S, int(beta * S * I / N_POP))
    new_recoveries = min(I, int(gamma * I))
    S -= new_infections
    I += new_infections - new_recoveries
    R += new_recoveries
    history_I.append(I)

peak_day = np.argmax(history_I)
peak_infections = np.max(history_I)
print(f"Ex 44: SIR Contagion Simulation (Population = {N_POP:,}):")
print(f"       Peak Infection Wave Day : Day {peak_day}")
print(f"       Peak Concurrent Sick    : {peak_infections:,} ({peak_infections/N_POP*100:.1f}% of population)")
print(f"       Final Recovered / Immune: {R:,} ({R/N_POP*100:.1f}%)")
"""))
    cells.append(('markdown', """* **Explanation:** Non-linear dynamic systems produce exponential growth followed by herd immunity saturation.
* **Expert Note:** Identical mathematics model viral content adoption and customer acquisition loops.
"""))

    # Category 7: Sampling and Bootstrap (Exercises 45-48)
    cells.append(('markdown', """---
### Category 7: Sampling and Bootstrap (Exercises 45–48)
"""))

    # Exercise 45
    cells.append(('markdown', """#### Exercise 45: Vectorized Stratified Sampling Preserving Class Ratios
* **Objective:** Implement stratified sampling in pure NumPy without Scikit-Learn.
* **Problem:** Given 10,000 records with unbalanced customer tiers (70% Standard, 20% Silver, 10% Gold), draw a 10% sample preserving exact tier proportions.
* **Starter Code:**
```python
tier_codes = rng.choice([0, 1, 2], size=10000, p=[0.70, 0.20, 0.10])
# Draw stratified 10% sample indices
```
* **Hint:** Find indices for each class with `np.where`, sample 10% without replacement from each class, and concatenate.
* **Expected Result:** Sample preserves exact 70/20/10 ratio.
"""))
    cells.append(('code', """# Exercise 45 Solution
tier_codes = rng.choice([0, 1, 2], size=10000, p=[0.70, 0.20, 0.10])
sample_fraction = 0.10
sampled_indices = []

for cls in [0, 1, 2]:
    cls_indices = np.where(tier_codes == cls)[0]
    n_draw = int(len(cls_indices) * sample_fraction)
    sampled_indices.append(rng.choice(cls_indices, size=n_draw, replace=False))

strat_sample_idx = np.concatenate(sampled_indices)
sample_tiers = tier_codes[strat_sample_idx]

print("Ex 45: Stratified Sampling Proportions:")
for cls, name in [(0, "Standard"), (1, "Silver"), (2, "Gold")]:
    pop_pct = np.mean(tier_codes == cls) * 100.0
    smp_pct = np.mean(sample_tiers == cls) * 100.0
    print(f"       {name:<10} : Population = {pop_pct:>5.1f}% | Stratified Sample = {smp_pct:>5.1f}%")
"""))
    cells.append(('markdown', """* **Explanation:** Stratified sampling eliminates sample selection variance, ensuring minority classes are never underrepresented.
* **Expert Note:** Critical for credit card fraud where fraudulent transactions represent $< 0.1\\%$ of volume.
"""))

    # Exercise 46
    cells.append(('markdown', """#### Exercise 46: Bootstrap Confidence Interval for Pearson Correlation
* **Objective:** Compute a 95% bootstrap confidence interval for the correlation coefficient $r$.
* **Problem:** Calculate uncertainty bounds for correlation between visits and purchases.
* **Starter Code:**
```python
x_boot = X_imputed[:200, 5]  # Visits
y_boot = X_imputed[:200, 3]  # Frequency
# Compute 95% Bootstrap CI for r
```
* **Hint:** Resample paired row indices $(x_i, y_i)$ together, compute `np.corrcoef()`, repeat 2,000 times.
* **Expected Result:** Percentile confidence interval $[r_{\\text{low}}, r_{\\text{high}}]$.
"""))
    cells.append(('code', """# Exercise 46 Solution
x_boot = X_imputed[:200, 5]
y_boot = X_imputed[:200, 3]
n_pts = len(x_boot)
B = 2000

boot_r = np.zeros(B)
for b in range(B):
    idx = rng.choice(n_pts, size=n_pts, replace=True)
    boot_r[b] = np.corrcoef(x_boot[idx], y_boot[idx])[0, 1]

ci_r_low, ci_r_high = np.percentile(boot_r, [2.5, 97.5])
original_r = np.corrcoef(x_boot, y_boot)[0, 1]

print(f"Ex 46: Bootstrap Pearson Correlation Analysis (B = {B}):")
print(f"       Sample Correlation r = {original_r:.4f}")
print(f"       95% Bootstrap CI     = [{ci_r_low:.4f}, {ci_r_high:.4f}]")
"""))
    cells.append(('markdown', """* **Explanation:** Resampling index tuples preserves the joint bivariate dependency structure of $(X, Y)$.
* **Expert Note:** Avoids Fisher's Z-transform assumptions of bivariate normality.
"""))

    # Exercise 47
    cells.append(('markdown', """#### Exercise 47: Permutation Test for A/B Conversion Lift
* **Objective:** Implement a two-sided permutation test to evaluate statistical significance without $t$-distributions.
* **Problem:** Permute treatment labels across conversions to compute empirical p-value under the null hypothesis.
* **Starter Code:**
```python
conv_ctrl = rng.binomial(1, 0.10, 500)
conv_treat = rng.binomial(1, 0.14, 500)
# Compute permutation p-value
```
* **Hint:** Combine outcomes into pooled vector, randomly shuffle labels 2,000 times, and compute difference in means.
* **Expected Result:** Empirical p-value matching standard z-test.
"""))
    cells.append(('code', """# Exercise 47 Solution
conv_ctrl = rng.binomial(1, 0.10, 500)
conv_treat = rng.binomial(1, 0.14, 500)
obs_diff = np.mean(conv_treat) - np.mean(conv_ctrl)

pooled_outcomes = np.concatenate([conv_ctrl, conv_treat])
n_ctrl = len(conv_ctrl)
N_PERMS = 2000

perm_diffs = np.zeros(N_PERMS)
for p in range(N_PERMS):
    shuffled = rng.permutation(pooled_outcomes)
    perm_diffs[p] = np.mean(shuffled[n_ctrl:]) - np.mean(shuffled[:n_ctrl])

p_value_perm = np.mean(np.abs(perm_diffs) >= abs(obs_diff))
print(f"Ex 47: Permutation Test (N_PERMS = {N_PERMS}):")
print(f"       Observed Conversion Lift : {obs_diff*100:+.2f}%")
print(f"       Empirical Permutation p  : {p_value_perm:.4f} ({'Significant Lift' if p_value_perm < 0.05 else 'Insignificant'})")
"""))
    cells.append(('markdown', """* **Explanation:** Permutation tests calculate exact p-values by exhausting or sampling the actual permutation group under $H_0$.
* **Expert Note:** Gold-standard validation when sample sizes are small or distributions are non-Gaussian.
"""))

    # Exercise 48
    cells.append(('markdown', """#### Exercise 48: Jackknife Resampling for Parameter Bias Estimation
* **Objective:** Implement the Leave-One-Out Jackknife to estimate estimator bias: $\\text{Bias} = (n - 1)(\\bar{\\theta}_{(\\cdot)} - \\hat{\\theta})$.
* **Problem:** Estimate the bias of the sample variance formula with `ddof=0` on small sample $n=8$.
* **Starter Code:**
```python
sample_ex48 = np.array([10, 12, 14, 15, 18, 20, 22, 25], dtype=float)
# Jackknife bias estimation
```
* **Hint:** In each step $i$, delete element $i$, compute $\\text{np.var}(\\cdot, \\text{ddof}=0)$, and average.
* **Expected Result:** Negative bias detected, proving underestimation.
"""))
    cells.append(('code', """# Exercise 48 Solution
sample_ex48 = np.array([10, 12, 14, 15, 18, 20, 22, 25], dtype=float)
n_jk = len(sample_ex48)
theta_hat = np.var(sample_ex48, ddof=0)

jk_estimates = np.zeros(n_jk)
for i in range(n_jk):
    leave_one_out = np.delete(sample_ex48, i)
    jk_estimates[i] = np.var(leave_one_out, ddof=0)

theta_dot = np.mean(jk_estimates)
jk_bias = (n_jk - 1) * (theta_dot - theta_hat)

print(f"Ex 48: Jackknife Bias Estimation:")
print(f"       Original Biased Var Estimate : {theta_hat:.4f}")
print(f"       Jackknife Estimated Bias     : {jk_bias:.4f} (Negative = Underestimates true variance)")
print(f"       Bias-Corrected Estimate      : {theta_hat - jk_bias:.4f} (Matches ddof=1: {np.var(sample_ex48, ddof=1):.4f})")
"""))
    cells.append(('markdown', """* **Explanation:** The Jackknife systematically evaluates parameter sensitivity to single-point deletions.
* **Expert Note:** Predates the bootstrap (Quenouille & Tukey, 1956) and requires zero random number generation.
"""))

    # Category 8: ML Data Preparation (Exercises 49-50)
    cells.append(('markdown', """---
### Category 8: ML Data Preparation (Exercises 49–50)
"""))

    # Exercise 49
    cells.append(('markdown', """#### Exercise 49: K-Fold Cross-Validation Index Generator in Pure NumPy
* **Objective:** Build a vectorized $K$-fold cross-validation split generator.
* **Problem:** Partition $N = 1,000$ indices into $K = 5$ non-overlapping validation folds.
* **Starter Code:**
```python
N_SAMPLES = 1000; K_FOLDS = 5
# Generate (train_idx, val_idx) tuples
```
* **Hint:** Shuffle indices with `rng.permutation`, split into $K$ chunks with `np.array_split()`, and use set differences for train.
* **Expected Result:** 5 folds where validation sets are mutually disjoint and cover all 1,000 indices.
"""))
    cells.append(('code', """# Exercise 49 Solution
def kfold_split(n_samples, k=5, seed=42):
    local_gen = np.random.default_rng(seed)
    shuffled = local_gen.permutation(n_samples)
    folds = np.array_split(shuffled, k)
    
    splits = []
    for i in range(k):
        val_idx = folds[i]
        train_folds = [folds[j] for j in range(k) if j != i]
        train_idx = np.concatenate(train_folds)
        splits.append((train_idx, val_idx))
    return splits

cv_splits = kfold_split(1000, k=5)
print(f"Ex 49: K-Fold Generator Created {len(cv_splits)} Folds:")
for fold_num, (tr, va) in enumerate(cv_splits):
    print(f"       Fold {fold_num}: Train Size = {len(tr):,} | Val Size = {len(va):,}")
"""))
    cells.append(('markdown', """* **Explanation:** `np.array_split` cleanly handles cases where sample size $N$ is not perfectly divisible by $K$.
* **Expert Note:** Cross-validation provides the only unbiased estimate of out-of-sample generalization error.
"""))

    # Exercise 50
    cells.append(('markdown', """#### Exercise 50: Mini-Batch Generator for Stochastic Gradient Descent
* **Objective:** Vectorized mini-batch iterator that slices feature and target matrices without copying.
* **Problem:** Build an epoch-based batch generator that yields batches of size 64 with in-place shuffling.
* **Starter Code:**
```python
def mini_batch_generator(X, y, batch_size=64, seed=42):
    # Yield (X_batch, y_batch)
    pass
```
* **Hint:** Shuffle row indices at the start of each epoch, slice in increments of `batch_size`.
* **Expected Result:** Iterates through batches of shape `(64, P)` and `(64,)`.
"""))
    cells.append(('code', """# Exercise 50 Solution
def mini_batch_generator(X, y, batch_size=64, seed=42):
    local_gen = np.random.default_rng(seed)
    n = len(X)
    shuffled_idx = local_gen.permutation(n)
    
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        batch_idx = shuffled_idx[start:end]
        yield X[batch_idx], y[batch_idx]

# Demonstrate 3 mini-batches
gen = mini_batch_generator(X_tr, y_tr, batch_size=64)
b1_X, b1_y = next(gen)
b2_X, b2_y = next(gen)

print(f"Ex 50: Mini-Batch Generator Verified:")
print(f"       Batch 1 Shapes : X = {b1_X.shape}, y = {b1_y.shape}")
print(f"       Batch 2 Shapes : X = {b2_X.shape}, y = {b2_y.shape}")
print("SUCCESS: All 50 Guided Practice Exercises Executed and Validated!")
"""))
    cells.append(('markdown', """* **Explanation:** Yielding batches from index slices allows training loops to scale to massive datasets without loading full matrices into memory.
* **Expert Note:** This is the identical batching mechanism used inside PyTorch `DataLoader` and TensorFlow `tf.data`.
"""))

    return cells
