"""
part08_debugging_lab.py - Section 58: 25 Production Debugging Lab Cases for Week 6 Day 36
Broken Code -> Expected Behavior -> Diagnosis -> Correct Code -> Senior Staff Explanation.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 58. The Industrial Debugging Lab: 25 Real-World Case Studies

In production machine learning systems, numerical bugs rarely crash with syntax errors. Instead, they fail silently: producing models with degraded revenue yield, biased statistical inferences, and memory leaks.

Each case study follows the diagnostic pattern:
```
Broken Code
    ↓
Expected Behavior
    ↓
Root Cause Diagnosis
    ↓
Correct Vectorized Code
    ↓
Senior Staff Engineer Explanation
```
"""))

    debug_cases = [
        (1, "Reduction Axis Omission in Multi-Feature Summary",
         """# Broken Code 01
feat_matrix = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
# Objective: Get the mean of each of the 2 features
feature_means = np.mean(feat_matrix)
""",
         "A 1D array of shape `(2,)` containing `[30.0, 40.0]`.",
         "Omitting `axis=0` causes `np.mean` to flatten the entire 2D array, returning a scalar `35.0`.",
         """# Correct Code 01
feat_matrix = np.array([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
feature_means = np.mean(feat_matrix, axis=0)
print("Case 01 Fixed:", feature_means)
""",
         "Always explicitly specify `axis=0` (across rows, preserving features) or `axis=1` (across columns, per sample)."),

        (2, "Silent NaN Propagation in Statistical Summary",
         """# Broken Code 02
data_with_nans = np.array([10.0, 20.0, np.nan, 40.0, 50.0])
sample_mean = np.mean(data_with_nans)
sample_std = np.std(data_with_nans)
""",
         "Valid numerical mean and standard deviation computed over the 4 valid numbers.",
         "Standard IEEE 754 arithmetic dictates that any operation involving `NaN` evaluates to `NaN`.",
         """# Correct Code 02
data_with_nans = np.array([10.0, 20.0, np.nan, 40.0, 50.0])
sample_mean = np.nanmean(data_with_nans)
sample_std = np.nanstd(data_with_nans, ddof=1)
print(f"Case 02 Fixed: Mean = {sample_mean:.2f}, Std = {sample_std:.2f}")
""",
         "Use `np.nanmean`, `np.nanstd`, `np.nanmedian` or explicit boolean mask `data[~np.isnan(data)]`."),

        (3, "Omission of Bessel's Correction in Inferential Sample Variance",
         """# Broken Code 03
sample_draw = np.array([102.0, 98.0, 105.0, 95.0, 100.0])
# Objective: Unbiased sample variance
s_squared = np.var(sample_draw)
""",
         "Unbiased sample variance dividing by $n-1 = 4$.",
         "`np.var` defaults to `ddof=0` (population variance, dividing by $n=5$), underestimating variance by 20%.",
         """# Correct Code 03
sample_draw = np.array([102.0, 98.0, 105.0, 95.0, 100.0])
s_squared = np.var(sample_draw, ddof=1)
print(f"Case 03 Fixed: Unbiased s^2 = {s_squared:.2f}")
""",
         "Always pass `ddof=1` in inferential statistics, confidence intervals, and hypothesis testing."),

        (4, "The $(N, 1)$ Target Outer Subtraction Broadcasting Disaster",
         """# Broken Code 04
y_pred = np.array([10.0, 20.0, 30.0])      # Shape: (3,)
y_true = np.array([[12.0], [18.0], [33.0]]) # Shape: (3, 1)
# Objective: 1D error vector
errors = y_pred - y_true
""",
         "A 1D residual vector of shape `(3,)`.",
         "Subtracting shape `(3, 1)` from `(3,)` broadcasts both into a `(3, 3)` outer matrix!",
         """# Correct Code 04
y_pred = np.array([10.0, 20.0, 30.0])
y_true = np.array([[12.0], [18.0], [33.0]]).ravel()
errors = y_pred - y_true
print("Case 04 Fixed: Residuals shape:", errors.shape, "Values:", errors)
""",
         "Always flatten target arrays with `.ravel()` or `.squeeze()` before computing loss residuals."),

        (5, "Silent Integer Truncation in Conversion Rates",
         """# Broken Code 05
conversions = np.array([15, 20, 25], dtype=int)
visitors = np.array([100, 200, 250], dtype=int)
# In some Python/C bindings or older operations
rate = conversions // visitors
""",
         "Floating-point conversion rates: `[0.15, 0.10, 0.10]`.",
         "Floor division `//` or untyped integer division truncates rates to `0`.",
         """# Correct Code 05
conversions = np.array([15, 20, 25], dtype=int)
visitors = np.array([100, 200, 250], dtype=int)
rate = conversions.astype(np.float64) / visitors
print("Case 05 Fixed: Rates:", rate)
""",
         "Always cast count arrays to `np.float64` before dividing."),

        (6, "Data Leakage: Preprocessing Full Matrix Prior to Splitting",
         """# Broken Code 06
X_all = np.array([[1.0], [2.0], [3.0], [100.0]])
# Leakage: Standardizing all data before split
X_scaled = (X_all - np.mean(X_all)) / np.std(X_all)
X_train = X_scaled[:3]
X_test = X_scaled[3:]
""",
         "Training set scaled strictly using training mean and standard deviation.",
         "Computing mean over `X_all` leaks outlier test point `100.0` into training distribution.",
         """# Correct Code 06
X_all = np.array([[1.0], [2.0], [3.0], [100.0]])
X_train_raw = X_all[:3]
X_test_raw = X_all[3:]

mu_tr = np.mean(X_train_raw)
sig_tr = np.std(X_train_raw, ddof=1)

X_train = (X_train_raw - mu_tr) / sig_tr
X_test = (X_test_raw - mu_tr) / sig_tr
print(f"Case 06 Fixed: X_train mean = {np.mean(X_train):.2f}, X_test scaled = {X_test.ravel()}")
""",
         "Split first, fit transformations strictly on training, then apply frozen parameters to test."),

        (7, "Min-Max Scaler Division-by-Zero on Constant Column",
         """# Broken Code 07
feat = np.array([5.0, 5.0, 5.0, 5.0])
scaled = (feat - np.min(feat)) / (np.max(feat) - np.min(feat))
""",
         "Graceful output of zeros without `NaN` or runtime warnings.",
         "When feature is constant, $x_{\\max} - x_{\\min} = 0$, producing $0 / 0 = \\text{NaN}$.",
         """# Correct Code 07
feat = np.array([5.0, 5.0, 5.0, 5.0])
range_val = np.max(feat) - np.min(feat)
scaled = np.zeros_like(feat) if range_val == 0 else (feat - np.min(feat)) / range_val
print("Case 07 Fixed: Safe Scaled Constant Feature:", scaled)
""",
         "Always check for zero denominator with `np.where` or threshold checking in scaling routines."),

        (8, "Accidental In-Place Mutation of Raw Data",
         """# Broken Code 08
def preprocess_features(X):
    X_scaled = X
    X_scaled -= np.mean(X_scaled, axis=0)
    return X_scaled
""",
         "Original feature matrix preserved untouched in caller scope.",
         "`X_scaled = X` creates a memory reference alias; `-=` mutates the original caller array in-place!",
         """# Correct Code 08
def preprocess_features(X):
    X_scaled = X.copy()
    X_scaled -= np.mean(X_scaled, axis=0)
    return X_scaled
""",
         "Always explicitly invoke `.copy()` when performing in-place mutations in functions."),

        (9, "Bootstrap Sampling Without Replacement Catastrophe",
         """# Broken Code 09
sample_data = np.array([10, 20, 30, 40, 50])
# Objective: Generate 100 bootstrap resamples
boot_means = [np.mean(rng.choice(sample_data, size=len(sample_data), replace=False)) for _ in range(100)]
""",
         "A non-degenerate distribution of bootstrap sample means with positive variance.",
         "`replace=False` just shuffles the original sample, meaning every resample has the identical mean `30.0`!",
         """# Correct Code 09
sample_data = np.array([10, 20, 30, 40, 50])
boot_means = [np.mean(rng.choice(sample_data, size=len(sample_data), replace=True)) for _ in range(100)]
print(f"Case 09 Fixed: Bootstrap SE = {np.std(boot_means, ddof=1):.4f} (Positive variance!)")
""",
         "The mathematical foundation of the bootstrap requires sampling **WITH replacement** (`replace=True`)."),

        (10, "Skewness Formula Power Denominator Mistake",
         """# Broken Code 10
x = np.array([1, 2, 3, 4, 100], dtype=float)
diff = x - np.mean(x)
skew = np.mean(diff ** 3) / np.mean(diff ** 2)
""",
         "Standardized skewness dimensionless coefficient.",
         "Denominator must be raised to power $3/2$ ($m_2^{1.5}$), otherwise it has units of $x$!",
         """# Correct Code 10
x = np.array([1, 2, 3, 4, 100], dtype=float)
diff = x - np.mean(x)
m2 = np.mean(diff ** 2)
m3 = np.mean(diff ** 3)
skew = m3 / (m2 ** 1.5)
print(f"Case 10 Fixed: Skewness = {skew:.4f}")
""",
         "Standardized moments normalize $m_k$ by $m_2^{k/2}$ to make them dimensionless."),

        (11, "Correlation Matrix Variable Axis Inversion (`rowvar`)",
         """# Broken Code 11
X_100x5 = rng.normal(0, 1, size=(100, 5))  # 100 samples, 5 features
corr_mat = np.corrcoef(X_100x5)
""",
         "A $5 \\times 5$ correlation matrix representing feature-to-feature linear relationships.",
         "`np.corrcoef` defaults to `rowvar=True` (rows are variables), producing a massive $100 \\times 100$ matrix!",
         """# Correct Code 11
X_100x5 = rng.normal(0, 1, size=(100, 5))
corr_mat = np.corrcoef(X_100x5, rowvar=False)
print("Case 11 Fixed: Correlation Matrix Shape:", corr_mat.shape)
""",
         "In standard machine learning where rows are samples and columns are features, pass `rowvar=False`."),

        (12, "Z-Score Outlier Iteration Masking Bug",
         """# Broken Code 12
data = np.array([10, 12, 11, 13, 100, 105])
# Repeatedly filtering without saving original index
for _ in range(2):
    z = (data - np.mean(data)) / np.std(data)
    data = data[np.abs(z) < 2.0]
""",
         "Identification of outlier rows aligned with original dataset index.",
         "Filtering array in-place changes sample size $N$ and causes index shifts, destroying original row alignment.",
         """# Correct Code 12
data = np.array([10, 12, 11, 13, 100, 105])
med = np.median(data)
mad = np.median(np.abs(data - med))
mod_z = 0.6745 * np.abs(data - med) / (mad + 1e-6)
is_outlier = mod_z > 3.5
print("Case 12 Fixed: Original Aligned Outlier Mask:", is_outlier)
""",
         "Always generate aligned boolean masks rather than mutating data length iteratively."),

        (13, "Stratified Sampling Sub-Array Index Confusion",
         """# Broken Code 13
labels = np.array([0, 0, 1, 1, 1])
# Intent: Sample 1 from class 0 and 1 from class 1
cls0_idx = np.where(labels == 0)[0]
cls1_idx = np.where(labels == 1)[0]
s0 = rng.choice(len(cls0_idx), 1)  # BUG: Chooses index in [0, len-1], not original row index!
""",
         "Valid original array row index.",
         "`rng.choice(len(cls0_idx))` samples from range $0$ to $K$, returning index inside the mask, not original row!",
         """# Correct Code 13
labels = np.array([0, 0, 1, 1, 1])
cls0_idx = np.where(labels == 0)[0]
s0 = rng.choice(cls0_idx, size=1, replace=False)
print("Case 13 Fixed: Sampled Original Row Index:", s0[0])
""",
         "Pass the actual index array to `rng.choice`, not the length integer!"),

        (14, "Log Transformation on Zero Values Producing $-\\infty$",
         """# Broken Code 14
page_views = np.array([0, 1, 5, 0, 12])
log_views = np.log(page_views)
""",
         "Finite numerical values ready for regression modeling.",
         "$\\ln(0) = -\\infty$, which corrupts all matrix multiplications with `NaN`.",
         """# Correct Code 14
page_views = np.array([0, 1, 5, 0, 12])
log_views = np.log1p(page_views)
print("Case 14 Fixed: Finite Log1p Views:", log_views)
""",
         "Always use `np.log1p(x)` for non-negative count data where zeros occur."),

        (15, "Misinterpreting Pearson Correlation $r \\approx 0$ as Independence",
         """# Broken Code 15
x = np.linspace(-5, 5, 100)
y = x ** 2
r = np.corrcoef(x, y)[0, 1]
# Junior assumption: Since r ~ 0, x and y are independent!
""",
         "Recognition that $x$ and $y$ have a perfect deterministic relationship.",
         "Pearson correlation only measures linear association. Quadratic symmetry yields $r = 0.0$.",
         """# Correct Code 15
x = np.linspace(-5, 5, 100)
y = x ** 2
r = np.corrcoef(x, y)[0, 1]
r_poly = np.corrcoef(x**2, y)[0, 1]
print(f"Case 15 Fixed: Linear r = {r:.4f}, Polynomial r = {r_poly:.4f} (Deterministic quadratic!)")
""",
         "Never conclude independence from $r \\approx 0$; always inspect scatter plots or fit non-linear kernels."),

        (16, "Two-Sample Welch t-Test Pooling Variance Inappropriately",
         """# Broken Code 16
g1 = rng.normal(10, 2, 20)
g2 = rng.normal(12, 10, 100)  # Unbalanced sample and unequal variance!
# Junior mistake: Assuming equal variance
s_pool = np.sqrt((np.var(g1) + np.var(g2)) / 2)
""",
         "Welch unpooled standard error accounting for unequal variances and sample sizes.",
         "Assuming equal variance when $\\sigma_1 \\neq \\sigma_2$ severely inflates Type I error.",
         """# Correct Code 16
g1 = rng.normal(10, 2, 20)
g2 = rng.normal(12, 10, 100)
se_welch = np.sqrt(np.var(g1, ddof=1)/len(g1) + np.var(g2, ddof=1)/len(g2))
t_stat = (np.mean(g2) - np.mean(g1)) / se_welch
print(f"Case 16 Fixed: Welch SE = {se_welch:.4f}, t = {t_stat:.4f}")
""",
         "Always default to Welch's t-test in production A/B testing; equal variance is almost never satisfied."),

        (17, "Normal Confidence Interval on Heavy-Tailed Skewed Data",
         """# Broken Code 17
skewed_claims = rng.exponential(scale=1000, size=15)
# Analytical normal CI
ci = np.mean(skewed_claims) + np.array([-1.96, 1.96]) * (np.std(skewed_claims, ddof=1) / np.sqrt(15))
""",
         "Confidence interval bounded within valid physical domain ($> 0$).",
         "When $n=15$ on exponential data, normal approximation yields a lower bound $< 0$, which is physically impossible!",
         """# Correct Code 17
skewed_claims = rng.exponential(scale=1000, size=15)
boot_ci = bootstrap_statistic(skewed_claims, stat_func=np.mean, n_bootstraps=2000, ci=95)
print(f"Case 17 Fixed: 95% Bootstrap CI: [{boot_ci['ci_lower']:.2f}, {boot_ci['ci_upper']:.2f}] (Strictly positive!)")
""",
         "Use non-parametric bootstrap resampling when sample sizes are small and distributions are heavily skewed."),

        (18, "Digitize Overflow Bin Edge Indexing Bug",
         """# Broken Code 18
scores = np.array([50, 70, 85, 100])
bins = np.array([60, 80, 100])
binned = np.digitize(scores, bins)
# Junior expects bin indices in [0, 2], but 100 produces index 3!
""",
         "Safe bin indices that map directly into category label arrays of length 3.",
         "`np.digitize` returns index $K$ for values $\\ge \\text{bins}[-1]$, causing index-out-of-bounds crashes.",
         """# Correct Code 18
scores = np.array([50, 70, 85, 100])
bins = np.array([60, 80, 100])
# Clip bin index to maximum valid index
binned_safe = np.clip(np.digitize(scores, bins, right=True), 0, len(bins) - 1)
print("Case 18 Fixed: Safe Bin Indices:", binned_safe)
""",
         "Pass `right=True` for inclusive upper bounds or explicitly clip bin indices."),

        (19, "Distance Matrix Broadcasting Dimension Omission",
         """# Broken Code 19
A = np.array([[1, 2], [3, 4]])      # Shape: (2, 2)
B = np.array([[5, 6], [7, 8], [9, 10]]) # Shape: (3, 2)
# Objective: (2, 3) distance matrix
diff = A - B
""",
         "A $(2, 3)$ distance matrix.",
         "Attempting `A - B` throws a `ValueError: operands could not be broadcast with shapes (2,2) (3,2)`.",
         """# Correct Code 19
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8], [9, 10]])
diff_tensor = A[:, None, :] - B[None, :, :]  # Shape: (2, 3, 2)
dist_matrix = np.linalg.norm(diff_tensor, axis=-1)
print("Case 19 Fixed: Pairwise Distances Shape:", dist_matrix.shape)
""",
         "Insert singleton dimensions `[:, None, :]` and `[None, :, :]` to broadcast across pairs."),

        (20, "Permutation Test Label Shuffling Asymmetry",
         """# Broken Code 20
ctrl = np.array([1, 0, 1, 0])
treat = np.array([1, 1, 1, 0])
# Bug: Only permuting the treatment array!
treat_shuffled = rng.permutation(treat)
""",
         "True null hypothesis distribution where group labels are completely interchangeable.",
         "Shuffling treatment alone does not exchange observations between control and treatment cohorts.",
         """# Correct Code 20
ctrl = np.array([1, 0, 1, 0])
treat = np.array([1, 1, 1, 0])
pooled = np.concatenate([ctrl, treat])
shuffled_pool = rng.permutation(pooled)
pseudo_ctrl = shuffled_pool[:len(ctrl)]
pseudo_treat = shuffled_pool[len(ctrl):]
print("Case 20 Fixed: Permuted Means:", np.mean(pseudo_treat), np.mean(pseudo_ctrl))
""",
         "In a permutation test, pool all data together before shuffling to simulate $H_0$."),

        (21, "Rolling Window Slicing Off-by-One Loss",
         """# Broken Code 21
series = np.arange(10)
W = 3
# Intent: 8 windows of size 3
windows = [series[i : i + W] for i in range(len(series) - W)]
""",
         "8 windows covering all elements up to the last point `9`.",
         "`range(len(series) - W)` misses the final window ending at the array boundary.",
         """# Correct Code 21
series = np.arange(10)
W = 3
windows = [series[i : i + W] for i in range(len(series) - W + 1)]
print(f"Case 21 Fixed: Total Windows = {len(windows)}, Last Window = {windows[-1]}")
""",
         "The number of sliding windows of size $W$ in an array of length $N$ is always $N - W + 1$."),

        (22, "Feature Alignment Destruction via Independent NaN Dropping",
         """# Broken Code 22
X1 = np.array([10.0, np.nan, 30.0, 40.0])
X2 = np.array([1.0, 2.0, 3.0, 4.0])
y_target = np.array([100, 200, 300, 400])

# Bug: Dropping NaNs on X1 independently
X1_clean = X1[~np.isnan(X1)]
# Now len(X1_clean) == 3, but len(X2) == 4, destroying row correspondence!
""",
         "Synchronized row alignment preserved across all feature columns and target $y$.",
         "Filtering columns individually misaligns indices and maps features to the wrong customer targets.",
         """# Correct Code 22
X1 = np.array([10.0, np.nan, 30.0, 40.0])
X2 = np.array([1.0, 2.0, 3.0, 4.0])
y_target = np.array([100, 200, 300, 400])

X_mat = np.column_stack([X1, X2])
complete_cases = ~np.isnan(X_mat).any(axis=1)

X_clean = X_mat[complete_cases]
y_clean = y_target[complete_cases]
print("Case 22 Fixed: Synchronized Rows Remaining:", len(y_clean))
""",
         "Always filter rows across the full matrix simultaneously using `~np.isnan(X).any(axis=1)`."),

        (23, "Monte Carlo Convergence Rate Miscalculation",
         """# Broken Code 23
# Engineer wants 10x higher precision on Monte Carlo pi
# Current N = 10,000 -> Engineer increases N to 100,000 expecting 10x error drop
""",
         "Understanding that Monte Carlo error scales as $O(1/\\sqrt{N})$.",
         "Increasing $N$ by $10\\times$ only reduces error by $\\sqrt{10} \\approx 3.16\\times$.",
         """# Correct Code 23
# To reduce error by exactly 10x, increase sample size by 10^2 = 100x
N_new = 10_000 * 100
print(f"Case 23 Fixed: Required Sample Size for 10x Precision: {N_new:,}")
""",
         "Monte Carlo convergence requires quadratic computational investment for linear gains in precision."),

        (24, "Test Set Scaling Leakage via Parameter Re-Fitting",
         """# Broken Code 24
# After split:
X_train_scaled = (X_train - np.mean(X_train, axis=0)) / np.std(X_train, axis=0)
# Junior re-fits on test set!
X_test_scaled = (X_test - np.mean(X_test, axis=0)) / np.std(X_test, axis=0)
""",
         "Test set transformed using frozen training parameters.",
         "Re-fitting parameters on the test set destroys out-of-sample evaluation validity.",
         """# Correct Code 24
X_train = np.array([[10.0, 20.0], [12.0, 22.0], [11.0, 21.0]])
X_test = np.array([[14.0, 24.0]])

mean_train = np.mean(X_train, axis=0)
std_train = np.std(X_train, axis=0, ddof=1)
std_train_safe = np.where(std_train == 0, 1.0, std_train)

X_train_scaled = (X_train - mean_train) / std_train_safe
X_test_scaled = (X_test - mean_train) / std_train_safe
print("Case 24 Fixed: Test set scaled using frozen training parameters strictly!")
""",
         "The test set must be treated as future unseen data; never calculate its mean to scale it."),

        (25, "Unweighted Averaging of A/B Conversion Rates",
         """# Broken Code 25
# Unbalanced A/B test
n_A, conv_A = 1000, 100   # p_A = 10%
n_B, conv_B = 10000, 1500 # p_B = 15%
# Junior computes overall pooled rate as simple average
p_pooled_bad = (0.10 + 0.15) / 2  # 12.5%
""",
         "True sample-weighted pooled conversion rate under $H_0$.",
         "Simple average ignores the $10\\times$ larger sample size of group B, producing a biased pooled rate.",
         """# Correct Code 25
n_A, conv_A = 1000, 100
n_B, conv_B = 10000, 1500
p_pooled_correct = (conv_A + conv_B) / (n_A + n_B)
print(f"Case 25 Fixed: True Pooled Conversion Rate: {p_pooled_correct*100:.2f}% (Weighted!)")
""",
         "Under $H_0$, the pooled proportion is $\\frac{\\sum \\text{Conversions}}{\\sum \\text{Visitors}}$, never the unweighted average of rates.")
    ]

    for num, title, broken, exp, diag, correct, expl in debug_cases:
        md = f"""#### Debug Case {num:02d}: {title}
* **Broken Code:**
```python
{broken.strip()}
```
* **Expected Behavior:** {exp}
* **Diagnosis:** {diag}
* **Senior Staff Explanation:** {expl}
"""
        cells.append(('markdown', md))
        cells.append(('code', correct.strip()))

    return cells
