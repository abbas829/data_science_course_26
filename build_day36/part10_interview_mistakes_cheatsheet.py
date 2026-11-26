"""
part10_interview_mistakes_cheatsheet.py - Sections 62, 63, 64 for Week 6 Day 36
Section 62: 125 Technical Interview Questions and Detailed Answers (7 Categories)
Section 63: 50 Common Mistakes & Anti-Patterns
Section 64: Comprehensive Industrial Cheat Sheet (32 Topics)
"""

def get_cells():
    cells = []

    # Section 62: Interview Preparation (125 Q&As)
    cells.append(('markdown', """## 62. FAANG & Enterprise Data Science Interview Preparation (125 Questions & Answers)

This section provides a complete question bank of 125 technical interview questions across 7 core domains:
1. **NumPy for Data Science** (Questions 1–25)
2. **Statistics with NumPy** (Questions 26–50)
3. **Broadcasting & Vectorization** (Questions 51–65)
4. **Feature Engineering** (Questions 66–80)
5. **Sampling & Simulation** (Questions 81–95)
6. **Data Preparation & Leakage** (Questions 96–110)
7. **Practical Industrial Case Scenarios** (Questions 111–125)

---
### Domain 1: NumPy for Data Science (Questions 1–25)

**Q01: Why is pure NumPy used for data science pipelines when Pandas exists?**
*Answer:* NumPy provides homogeneous contiguous memory buffers (`C_CONTIGUOUS`), zero Python object overhead, hardware SIMD vectorization, and minimal memory footprint. In high-throughput streaming pipelines, Monte Carlo simulations, and deep learning data loaders, NumPy is $5\\times$ to $50\\times$ faster than Pandas and consumes a fraction of the RAM.

**Q02: What happens when an arithmetic reduction is performed on an array containing a single `np.nan`?**
*Answer:* In standard IEEE 754 floating-point arithmetic, `NaN` propagates through all mathematical operations ($x + \\text{NaN} = \\text{NaN}$). Functions like `np.sum()`, `np.mean()`, and `np.std()` return `NaN`. Data scientists must use `np.nanmean()`, `np.nanstd()`, or apply boolean masks `arr[~np.isnan(arr)]`.

**Q03: Explain the difference between `np.isnan(x)` and `np.isfinite(x)`.**
*Answer:* `np.isnan(x)` tests strictly for missing or undefined numbers. `np.isfinite(x)` tests whether a number is a valid, real, bounded value, returning `False` for both `NaN` and positive/negative infinity ($+\\infty, -\\infty$).

**Q04: How do you identify constant features (zero variance) in a 2D matrix without loops?**
*Answer:* Compute `np.var(X, axis=0) == 0.0` or check if `np.ptp(X, axis=0) == 0.0` (peak-to-peak range). Features with zero variance provide zero predictive information and cause divide-by-zero errors during scaling.

**Q05: Why does `np.mean(X)` flatten a 2D matrix, and how do you compute column-wise means?**
*Answer:* By default, `axis=None`, which reduces the entire tensor into a scalar float. To compute column-wise means (across rows, preserving features), pass `axis=0`. To compute row-wise means, pass `axis=1`.

**Q06: How does NumPy store multi-dimensional arrays in physical RAM?**
*Answer:* As a 1D contiguous block of bytes described by an array header containing metadata: `dtype`, `shape` tuple, `strides` tuple, and memory buffer pointer.

**Q07: What is the memory implication of using `float64` vs `float32` in a 100M-element dataset?**
*Answer:* `float64` consumes 8 bytes per number ($800\\text{ MB}$ total); `float32` consumes 4 bytes ($400\\text{ MB}$). In large-scale ML, using `float32` cuts memory bandwidth in half and doubles cache throughput.

**Q08: How do you replace all missing values in an array with the median without mutating the original?**
*Answer:* `clean_arr = np.where(np.isnan(arr), np.nanmedian(arr), arr)`.

**Q09: What is the difference between `df.to_numpy()` and `df.values`?**
*Answer:* `df.values` is legacy and behaves inconsistently across extension dtypes. `df.to_numpy()` is the modern, explicit Pandas API allowing explicit control over dtype casting and copying.

**Q10: What does `np.shares_memory(a, b)` verify?**
*Answer:* It determines whether two arrays share any portion of their underlying memory buffer. Slices (`a[1:5]`) return views that share memory, whereas boolean indexing (`a[a > 0]`) creates independent copies.

**Q11: How do you convert a 1D array of shape `(N,)` into a 2D column vector of shape `(N, 1)`?**
*Answer:* `arr[:, None]`, `arr[:, np.newaxis]`, or `arr.reshape(-1, 1)`.

**Q12: How do you compute the memory size of an array in megabytes?**
*Answer:* `arr.nbytes / (1024 ** 2)`.

**Q13: Why does `np.loadtxt` fail on real-world business datasets?**
*Answer:* It requires every entry to be parseable to a single homogeneous dtype and fails on missing values or irregular string delimiters. `np.genfromtxt` or `pd.read_csv().to_numpy()` is preferred.

**Q14: Explain the operational purpose of `np.clip()`.**
*Answer:* It clamps values outside an interval $[a, b]$ to the interval boundaries without changing array length, commonly used for winsorizing extreme outliers or enforcing physical bounds (e.g. probabilities in $[0, 1]$).

**Q15: How can you find the index of the observation closest to a target scalar?**
*Answer:* `closest_idx = np.argmin(np.abs(arr - target_val))`.

**Q16: How do you count unique categorical codes and their frequencies in pure NumPy?**
*Answer:* `unique_codes, counts = np.unique(arr, return_counts=True)`.

**Q17: What is the computational complexity of `np.sort()` in modern NumPy?**
*Answer:* $O(N \\log N)$ using introsort (a hybrid of quicksort, heapsort, and insertion sort).

**Q18: What is the difference between `np.sort(arr)` and `np.argsort(arr)`?**
*Answer:* `np.sort()` returns a sorted copy of array values; `np.argsort()` returns the integer indices that would sort the array, essential for ranking and sorting multiple parallel matrices synchronously.

**Q19: How do you invert a permutation index array in NumPy?**
*Answer:* `inv_perm = np.empty_like(perm); inv_perm[perm] = np.arange(len(perm))`.

**Q20: How do you detect infinite values resulting from divide-by-zero?**
*Answer:* `np.isinf(arr)`. To check specifically for positive or negative infinity: `np.isneginf(arr)`, `np.isposinf(arr)`.

**Q21: How do you compute a running cumulative sum of features along time?**
*Answer:* `np.cumsum(X, axis=0)`.

**Q22: Why should you avoid iterating over NumPy arrays with Python `for` loops?**
*Answer:* Python loops incur per-element dynamic type-checking, pointer chasing, and bytecode interpreter overhead ($10\\times$ to $100\\times$ slower). Vectorized operations execute compiled C/Fortran SIMD instructions directly in CPU registers.

**Q23: How do you concatenate two 2D matrices horizontally?**
*Answer:* `np.hstack([A, B])`, `np.column_stack([A, B])`, or `np.concatenate([A, B], axis=1)`.

**Q24: What is the effect of `np.squeeze()` on a tensor?**
*Answer:* It strips out all single-dimensional axes (axes of length 1), transforming a shape `(100, 1)` into `(100,)`.

**Q25: What is an array view and when does advanced indexing create a copy?**
*Answer:* A view shares the original buffer via modified strides or offsets. Advanced indexing (using integer arrays or boolean masks) **always creates a memory copy** because the selected elements may not follow a regular stride in memory.

---
### Domain 2: Statistics with NumPy (Questions 26–50)

**Q26: What is Bessel's correction and why does `np.var` default to `ddof=0`?**
*Answer:* Dividing sample squared deviations by $n$ underestimates true population variance because points are closer to sample mean $\\bar{x}$ than population mean $\\mu$. Bessel's correction divides by $n-1$ (`ddof=1`) to yield an unbiased estimator. NumPy defaults to `ddof=0` because from a pure mathematical/linear algebra definition, variance is the average squared distance from the centroid.

**Q27: What is the breakdown point of the sample mean vs the sample median?**
*Answer:* The sample mean has a breakdown point of $0\\%$ (a single outlier at $\\infty$ ruins the mean). The sample median has a breakdown point of $50\\%$ (up to half the data can be corrupted without ruining the median).

**Q28: When is standard deviation preferred over IQR?**
*Answer:* Standard deviation is mathematically optimal and maximally efficient for Gaussian (normal) distributions without outliers. IQR is preferred for skewed, multimodal, or contaminated heavy-tailed data.

**Q29: Explain the difference between Pearson correlation and Spearman rank correlation.**
*Answer:* Pearson measures linear association between continuous variables; Spearman measures monotonic association by computing Pearson correlation on ordinal ranks, making it immune to non-linear stretching and extreme outliers.

**Q30: Why can two variables have a Pearson correlation of $0.0$ while being $100\\%$ deterministically dependent?**
*Answer:* Pearson measures strictly linear relationships. A symmetrical relationship like $y = x^2$ on $[-10, 10]$ produces covariance of 0 because positive and negative slopes cancel out perfectly.

**Q31: What is the formula for the sample skewness coefficient in NumPy?**
*Answer:* Standardized 3rd central moment: $G_1 = \\frac{m_3}{m_2^{1.5}} = \\frac{\\frac{1}{n} \\sum (x - \\bar{x})^3}{\\left(\\frac{1}{n} \\sum (x - \\bar{x})^2\\right)^{1.5}}$, multiplied by $\\frac{\\sqrt{n(n-1)}}{n-2}$ for sample bias correction.

**Q32: Explain what positive skewness implies about the relationship between mean and median.**
*Answer:* In right-skewed distributions, the mean is pulled to the right by extreme high values, so $\\text{Mean} > \\text{Median}$.

**Q33: What is excess kurtosis and why is it centered at $0$ rather than $3$?**
*Answer:* Standard kurtosis is $\\beta_2 = m_4 / m_2^2$, which equals $3.0$ for any normal distribution. Excess kurtosis subtracts 3 so that Gaussian distributions have excess kurtosis of 0; positive values (leptokurtic) indicate heavier tails than normal.

**Q34: How do you construct Tukey's IQR fences for outlier detection?**
*Answer:* $\\text{IQR} = Q_3 - Q_1$. Lower fence $= Q_1 - 1.5 \\times \\text{IQR}$; Upper fence $= Q_3 + 1.5 \\times \\text{IQR}$.

**Q35: Why does standard Z-score outlier detection suffer from masking?**
*Answer:* Extreme outliers inflate both sample mean $\\bar{x}$ and sample standard deviation $s$ quadratically, shrinking the computed Z-scores for other outliers and allowing them to go undetected.

**Q36: What is the Median Absolute Deviation (MAD) and its relation to standard deviation?**
*Answer:* $\\text{MAD} = \\text{median}(|x_i - \\text{median}(x)|)$. For a normal distribution, $\\sigma \\approx 1.4826 \\times \\text{MAD}$.

**Q37: How do you compute the covariance matrix of a feature matrix in NumPy?**
*Answer:* `np.cov(X, rowvar=False)`.

**Q38: Why does covariance depend on feature scale while correlation does not?**
*Answer:* Covariance carries units $[X] \\times [Y]$. Correlation divides covariance by $s_X s_Y$, canceling physical units into a standardized dimensionless ratio in $[-1, 1]$.

**Q39: What does the Central Limit Theorem state about the sampling distribution of the mean?**
*Answer:* For independent, identically distributed samples with finite variance $\\sigma^2$, the distribution of the standardized sample mean $\\frac{\\bar{X}_n - \\mu}{\\sigma / \\sqrt{n}}$ converges to $\\mathcal{N}(0, 1)$ as $n \\to \\infty$, regardless of the population distribution shape.

**Q40: How does Standard Error (SE) scale with sample size $n$?**
*Answer:* Inversely with the square root: $\\text{SE} = \\sigma / \\sqrt{n}$. To cut standard error in half, sample size must quadruple ($4\\times$).

**Q41: State the correct frequentist interpretation of a 95% confidence interval $[L, U]$.**
*Answer:* Under hypothetical repeated sampling, 95% of intervals constructed by this procedure will contain the fixed, true population parameter. It is NOT the probability that the true parameter lies in this specific interval.

**Q42: What is the bootstrap principle?**
*Answer:* Treating the empirical sample as a plug-in surrogate for the unknown population, approximating sampling distributions by repeatedly resampling of size $n$ **with replacement**.

**Q43: When should you use bootstrap standard errors over analytical formulas?**
*Answer:* When estimating parameters without clean analytical SE formulas (e.g. median, percentiles, Gini coefficient) or when distributions violate normality assumptions.

**Q44: What is a p-value in hypothesis testing?**
*Answer:* The probability of observing a test statistic at least as extreme as the observed value, assuming the null hypothesis $H_0$ is true.

**Q45: What is the difference between Type I and Type II error?**
*Answer:* Type I error ($\\alpha$) is a false positive (rejecting true $H_0$). Type II error ($\\beta$) is a false negative (failing to reject false $H_0$). Statistical power is $1 - \\beta$.

**Q46: Why is Welch's t-test preferred over Student's standard t-test?**
*Answer:* Student's t-test assumes equal variances (homoscedasticity). Welch's t-test does not assume equal variances, protecting against inflated Type I errors when variances and sample sizes differ.

**Q47: What is Cohen's $d$ and why is it necessary alongside a p-value?**
*Answer:* Cohen's $d = (\\bar{x}_1 - \\bar{x}_2) / s_{\\text{pooled}}$ measures effect size (practical significance). With massive sample sizes ($N > 100,000$), trivially tiny differences produce $p < 0.001$, but Cohen's $d < 0.01$ shows the effect has zero business importance.

**Q48: What does Simpson's Paradox demonstrate in correlation analysis?**
*Answer:* A statistical trend that appears in aggregated data can reverse or disappear when data is partitioned into sub-groups due to confounding.

**Q49: How do you compute the pooled conversion rate in an A/B test?**
*Answer:* $p_{\\text{pooled}} = \\frac{\\text{Total Conversions}}{\\text{Total Visitors}} = \\frac{c_A + c_B}{n_A + n_B}$, never the unweighted average $(p_A + p_B)/2$.

**Q50: How do you detect multicollinearity using correlation matrix eigenvalues?**
*Answer:* Compute condition number $\\kappa = \\sqrt{\\lambda_{\\max} / \\lambda_{\\min}}$. If $\\kappa > 30$, strong linear dependencies exist among features.

---
### Domain 3: Broadcasting & Vectorization (Questions 51–65)

**Q51: State the two NumPy broadcasting rules.**
*Answer:* Trailing axes are matched backwards. Two dimensions are compatible if: (1) they are equal, or (2) one of them is 1.

**Q52: Given array A of shape `(100, 1, 5)` and B of shape `(100, 8, 1)`, what is the shape of `A + B`?**
*Answer:* `(100, 8, 5)`.

**Q53: How do you compute all pairwise Euclidean distances between matrix A `(M, D)` and B `(N, D)` using broadcasting?**
*Answer:* `np.linalg.norm(A[:, None, :] - B[None, :, :], axis=-1)` of shape `(M, N)`.

**Q54: Why does broadcasting save memory over `np.repeat` or `np.tile`?**
*Answer:* Broadcasting sets stride to 0 along the expanded dimension, reading the same memory address repeatedly without allocating duplicate array copies.

**Q55: What error occurs when broadcasting fails?**
*Answer:* `ValueError: operands could not be broadcast together with shapes ...`.

**Q56: How do you standardize a 2D matrix `(N, P)` using broadcasting?**
*Answer:* `(X - np.mean(X, axis=0)) / np.std(X, axis=0, ddof=1)`. Mean has shape `(P,)` and broadcasts across rows.

**Q57: What is the outer product of two 1D vectors `u` and `v` using broadcasting?**
*Answer:* `u[:, None] * v[None, :]`.

**Q58: How do you subtract row-wise means from a matrix `(N, P)` using broadcasting?**
*Answer:* `X - np.mean(X, axis=1, keepdims=True)`. Shape `(N, 1)` broadcasts across columns.

**Q59: What does `keepdims=True` do in reduction operations?**
*Answer:* Retains reduced axes with size 1, allowing the result to broadcast directly against the input tensor without manual reshaping.

**Q60: Why is `np.einsum` often faster than chained matrix multiplications?**
*Answer:* It executes tensor contractions in a single optimized C kernel without allocating intermediate temporary array buffers.

**Q61: How do you compute a batch matrix multiplication of shape `(B, N, K)` and `(B, K, M)`?**
*Answer:* `A @ B` or `np.einsum('bik,bkm->bim', A, B)`.

**Q62: What is the broadcast trap when computing residual errors between `y_hat` of shape `(N,)` and `y` of shape `(N, 1)`?**
*Answer:* Broadcasting expands both into an $(N, N)$ outer subtraction matrix, causing massive memory allocation and catastrophic mathematical errors.

**Q63: How do you broadcast a 1D weight vector `(P,)` across a 3D batch tensor `(B, N, P)`?**
*Answer:* Direct multiplication `tensor * weights` matches trailing dimension $P$ automatically.

**Q64: What is the difference between `np.vectorize` and true SIMD vectorization?**
*Answer:* `np.vectorize` is a syntactic convenience wrapper running a standard Python `for` loop under the hood. True vectorization executes compiled C loops on contiguous arrays.

**Q65: How do you compute pairwise correlation between all columns without Pandas?**
*Answer:* `np.corrcoef(X, rowvar=False)`.

---
### Domain 4: Feature Engineering (Questions 66–80)

**Q66: Why do we use `np.log1p(x)` instead of `np.log(x)`?**
*Answer:* `np.log1p(x)` computes $\\ln(1 + x)$ with high numerical precision near zero and avoids $\\ln(0) = -\\infty$ crashes.

**Q67: How do you encode cyclical features like hour of day `[0, 23]` in pure NumPy?**
*Answer:* $\\theta = 2\\pi \\times \\text{hour} / 24$; $\\sin(\\theta)$ and $\\cos(\\theta)$ coordinates on unit circle.

**Q68: What is the purpose of polynomial feature expansion?**
*Answer:* Allows linear models to learn quadratic and cubic non-linear response curves ($x, x^2, x^3$).

**Q69: What is the curse of dimensionality associated with polynomial features?**
*Answer:* Dimensionality grows combinatorially as $\\binom{P+d}{d}-1$, causing memory explosion and overfitting.

**Q70: How do you construct an interaction feature between feature A and feature B?**
*Answer:* Element-wise product `A * B` stacked as a new column.

**Q71: Why should ratio features include epsilon damping?**
*Answer:* To prevent divide-by-zero crashes: `x / (y + 1e-6)`.

**Q72: How does `np.digitize` perform numerical binning?**
*Answer:* Maps continuous values into integer bin interval indices.

**Q73: What is the difference between quantile binning (`qcut`) and uniform-width binning (`cut`)?**
*Answer:* Quantile binning ensures each bin contains equal observation counts; uniform-width binning partitions continuous range into equal-length intervals regardless of density.

**Q74: What is rank transformation and why is it robust to outliers?**
*Answer:* Replaces raw values with ordinal positions ($1, \\dots, N$). Since the maximum rank is bounded by $N$, an extreme value of $10^9$ has the same rank as $10^3$.

**Q75: When is row-wise $L_2$ normalization necessary?**
*Answer:* When evaluating directional cosine similarity, such as text TF-IDF vectors, LLM embeddings, and image feature descriptors.

**Q76: When is row-wise $L_1$ normalization necessary?**
*Answer:* When rows represent probability distributions or portfolio allocation budgets that must sum to $1.0$.

**Q77: How do you calculate distance from each sample to multiple cluster centroids?**
*Answer:* `np.linalg.norm(X[:, None, :] - centroids[None, :, :], axis=-1)`.

**Q78: Why does Box-Cox transformation require strictly positive inputs?**
*Answer:* The power transform formula $y^{(\\lambda)} = (y^\\lambda - 1)/\\lambda$ relies on real powers and logarithms that are undefined for non-positive numbers.

**Q79: What is frequency encoding of categorical codes?**
*Answer:* Replacing each category code with its normalized empirical proportion in the dataset.

**Q80: How does winsorization differ from truncation?**
*Answer:* Truncation deletes rows outside quantile fences, shrinking sample size $N$. Winsorization caps extreme values at fence limits, preserving $N$.

---
### Domain 5: Sampling & Simulation (Questions 81–95)

**Q81: Why was `np.random.default_rng()` introduced over `np.random.seed()`?**
*Answer:* Replaced legacy Mersenne Twister with the 128-bit **PCG64** BitGenerator, offering superior statistical randomness, thread safety, and independent parallel streams.

**Q82: What is the difference between sampling with and without replacement?**
*Answer:* Without replacement (`replace=False`) ensures each item is drawn at most once. With replacement (`replace=True`) allows items to be drawn multiple times, necessary for bootstrap resampling.

**Q83: How does Monte Carlo error scale with sample size?**
*Answer:* Proportional to $1 / \\sqrt{N}$. Cutting error by $10\\times$ requires $100\\times$ more samples.

**Q84: How do you simulate Geometric Brownian Motion for stock prices in pure NumPy?**
*Answer:* $S_t = S_0 \\exp\\left( \\text{cumsum}\\left( (\\mu - 0.5\\sigma^2)dt + \\sigma \\sqrt{dt} \\cdot Z \\right) \\right)$.

**Q85: What is an absorbing barrier in a stochastic simulation?**
*Answer:* A state from which the system cannot exit once entered (e.g. account balance reaching zero / churn).

**Q86: How do you perform a permutation test in pure NumPy?**
*Answer:* Pool outcomes, permute combined array with `rng.permutation`, split into pseudo-groups, and compute test statistic difference over $B$ iterations.

**Q87: What is antithetic variates variance reduction in Monte Carlo?**
*Answer:* Using paired negatively correlated draws ($Z$ and $-Z$) so that variance of their average is strictly less than independent simulation variance.

**Q88: How do you generate reproducible random streams across parallel workers?**
*Answer:* Use `BitGenerator.spawn(n_workers)` to create statistically independent non-overlapping streams.

**Q89: What is the Jackknife resampling method?**
*Answer:* A deterministic leave-one-out resampling technique that computes estimates on $N$ sub-samples of size $n-1$ to quantify parameter bias.

**Q90: How do you simulate Poisson customer arrival intervals?**
*Answer:* `rng.exponential(scale=1.0 / lambda_rate, size=N)`.

**Q91: What is Value at Risk (VaR 95%) in financial simulation?**
*Answer:* The negative 5th percentile of simulated portfolio returns, representing the maximum expected loss with 95% confidence.

**Q92: How does Conditional Value at Risk (CVaR) differ from VaR?**
*Answer:* VaR is a threshold cutoff; CVaR (Expected Shortfall) is the expected loss given that loss exceeds the VaR threshold.

**Q93: How do you sample $K$ random rows from a matrix without replacement?**
*Answer:* `X[rng.choice(len(X), size=K, replace=False)]`.

**Q94: What does the Law of Large Numbers guarantee?**
*Answer:* Convergence in probability of the sample average to the population mathematical expectation as sample size grows to infinity.

**Q95: How do you implement stratified sampling in NumPy without external libraries?**
*Answer:* Identify row indices for each class with `np.where`, sample proportionally from each index subset, and concatenate.

---
### Domain 6: Data Preparation & Leakage (Questions 96–110)

**Q96: What is data leakage in machine learning preprocessing?**
*Answer:* Calculating transformation parameters (e.g. mean, variance, quantile fences) using information from outside the training partition.

**Q97: Why is fitting a scaler on the entire dataset before train/test splitting catastrophic?**
*Answer:* Test set statistics bleed into training parameters, inflating cross-validation performance and leading to severe generalization degradation in production.

**Q98: How should missing values in the test set be imputed?**
*Answer:* Using the imputation values (e.g. medians) computed strictly from the **training split**.

**Q99: What are the target invariants for training data standardized with Z-score?**
*Answer:* $\\mu_{\\text{train}} = 0.0$ and $\\sigma_{\\text{train}} = 1.0$.

**Q100: Why do test set standardized features NOT have mean 0 and std 1?**
*Answer:* Test data is an independent out-of-sample realization. Forcing test data to have mean 0 by re-fitting is a data leakage error.

**Q101: What is the difference between Min-Max scaling and Robust scaling?**
*Answer:* Min-Max maps bounded data into $[0, 1]$ using $\\min$ and $\\max$, which are extremely sensitive to outliers. Robust scaling centers by median and divides by IQR, resisting outlier corruption.

**Q102: How do you handle missing values in target vector $y$?**
*Answer:* Training rows with missing target values must be dropped; imputing synthetic values into targets introduces artificial bias into loss gradients.

**Q103: What dimension bug occurs when passing target vector $y$ of shape `(N, 1)` to Scikit-Learn?**
*Answer:* Triggers `DataConversionWarning: A column-vector y was passed when a 1d array was expected.` Always call `y.ravel()`.

**Q104: How do you generate a $K$-fold cross-validation split in pure NumPy?**
*Answer:* Permute indices, split into $K$ chunks with `np.array_split`, and use set differences to form training folds.

**Q105: What is the danger of high multicollinearity in linear regression?**
*Answer:* Inverts singular or near-singular covariance matrices, causing weight variance to explode ($X^T X$ has condition number $\\gg 30$).

**Q106: How do you invert a standardized matrix back to original physical units?**
*Answer:* $X_{\\text{raw}} = X_{\\text{scaled}} \\cdot \\sigma + \\mu$.

**Q107: Why should near-zero variance features be eliminated before training?**
*Answer:* They provide zero discriminative signal and risk divide-by-zero instabilities during scaling.

**Q108: How do you build an online streaming variance accumulator?**
*Answer:* Using Welford's algorithm to update mean and sum of squared differences incrementally in $O(1)$ memory.

**Q109: What is the difference between simple random splitting and time-series splitting?**
*Answer:* Simple random splitting shuffles observations across all time, creating forward-looking leakage. Time-series splitting strictly enforces chronological ordering (train on past, evaluate on future).

**Q110: How do you verify that feature matrix $X$ and target $y$ are aligned after filtering?**
*Answer:* Check `assert len(X) == len(y)` and ensure filtering masks are applied synchronously to both tensors simultaneously.

---
### Domain 7: Practical Industrial Case Scenarios (Questions 111–125)

**Q111: Production Scenario: A model's test AUC is 0.94 in staging but drops to 0.61 immediately upon deployment. What is the primary numerical hypothesis?**
*Answer:* Target leakage or preprocessing leakage. Scaling parameters, future target indicators, or ID features were calculated globally across both splits prior to training.

**Q112: Production Scenario: An e-commerce A/B test has sample size $N_A = 10,000,000$ and detects a conversion difference of $+0.0002$ with $p = 0.0001$. What should you advise executive leadership?**
*Answer:* Advise against deployment based purely on the p-value. Massive sample sizes render trivial, unnoticeable noise differences statistically significant ($p < 0.001$). Compute Cohen's $d$ and evaluate business ROI against engineering rollout cost.

**Q113: Production Scenario: An automated anomaly detection pipeline flags 40% of normal transactions on Black Friday. What failed numerically?**
*Answer:* The model relied on standard deviation/Z-score thresholds computed during standard baseline periods. High-volume holiday shopping surges represent seasonal structural shifts, not fraudulent anomalies. Use rolling adaptive quantile fences.

**Q114: Production Scenario: A high-frequency trading pipeline encounters severe memory latency during pairwise distance calculations. How do you optimize without extra RAM?**
*Answer:* Process matrix in contiguous chunks of size 500 to 1,000 rows to fit within L3 CPU cache, avoiding allocation of the full $O(N^2)$ distance tensor.

**Q115: Production Scenario: Credit card fraud dataset has 99.9% legitimate transactions and 0.1% fraud. A simple random train/test split results in 0 fraud cases in the test set. How do you fix this in pure NumPy?**
*Answer:* Implement stratified sampling: partition row indices by class label, draw test fractions independently from each class, and concatenate.

**Q116: Production Scenario: In a SaaS user table, customer income has a skewness of $+4.8$. A linear regression model exhibits heavy heteroscedasticity. What transformation resolves this?**
*Answer:* Apply `np.log1p()` to compress the heavy right tail, stabilizing residual variance and restoring normality.

**Q117: Production Scenario: A data pipeline encounters integer overflow when squaring large user transaction counts. What dtype must be enforced?**
*Answer:* Cast array to `np.int64` or `np.float64` prior to exponentiation; standard 32-bit integers silently roll over to negative numbers at $2^{31} - 1$.

**Q118: Production Scenario: A junior engineer detects 50 spending outliers using Tukey's IQR rule and immediately drops the rows. Why is this dangerous for a luxury retail business?**
*Answer:* Those 50 outliers are the luxury brand's highest-spending VIP accounts (whales) generating the majority of corporate profit. Deleting them destroys the model's ability to identify high-value customer acquisitions.

**Q119: Production Scenario: A Monte Carlo option pricing simulation takes 45 minutes to run. How do you achieve $4\\times$ speedup without reducing precision?**
*Answer:* Implement antithetic variates variance reduction ($Z$ and $-Z$), which cuts variance by $\\approx 50\\%$, allowing equivalent precision with half the simulation paths, combined with vectorized NumPy array batches.

**Q120: Production Scenario: An analytics query calculates customer churn probability using linear regression and outputs values of $-0.15$ and $+1.25$. How do you fix this numerically?**
*Answer:* Bounded probability metrics must be modeled using logistic sigmoid transformations $\\sigma(z) = 1 / (1 + e^{-z})$ or transformed with logit mappings to respect $[0, 1]$ bounds.

**Q121: Production Scenario: Customer tenure in months is correlated with purchase count ($r = 0.88$). A linear regression model exhibits unstable weights. What diagnostic and remedy apply?**
*Answer:* Multicollinearity diagnostic: compute condition number $\\kappa > 30$. Remedy: construct a ratio feature `purchases_per_month = purchases / tenure` and drop one of the redundant collinear raw features.

**Q122: Production Scenario: In a clinical trial A/B test, group A has variance $s_A^2 = 4$ ($n_A = 30$) and group B has variance $s_B^2 = 36$ ($n_B = 100$). Which hypothesis test statistic must be used?**
*Answer:* Welch's t-test with Satterthwaite degrees of freedom. Pooling variances here is mathematically invalid and severely distorts test confidence.

**Q123: Production Scenario: You need to estimate the 95% confidence interval for the 90th percentile of server response latency ($P_{90}$). Analytical formulas are intractable. What do you execute?**
*Answer:* Non-parametric bootstrap resampling: draw 2,000 resamples with replacement, calculate $P_{90}$ on each resample, and take the 2.5th and 97.5th percentiles of the bootstrap distribution.

**Q124: Production Scenario: Two customer rating metrics correlate strongly, but a scatter plot shows two isolated clusters with negative trends within each cluster. What phenomenon is this?**
*Answer:* Simpson's Paradox caused by an unobserved confounding segment (e.g. enterprise vs retail accounts). Model the clusters separately or introduce a dummy interaction term.

**Q125: Production Scenario: A model pipeline deployed in Docker throws `ValueError: Input contains NaN, infinity or a value too large for dtype('float64')`. How do you design an automated gate?**
*Answer:* Deploy our `validate_numeric_data(X)` framework before model inference. Check `np.isfinite(X).all()`, impute pre-fit medians on NaNs, and raise structured alerts on domain boundary violations.
"""))

    # Section 63: 50 Common Mistakes & Anti-Patterns
    cells.append(('markdown', """## 63. 50 Production Mistakes & Anti-Patterns in Numerical Data Science

Here are 50 high-leverage errors with concrete code illustrations, diagnoses, and industrial solutions.
"""))

    mistakes = [
        ("Calling np.mean on array with NaNs", "np.mean(X)", "np.nanmean(X)", "Returns NaN; use nan-aware reduction."),
        ("Omission of ddof=1 in sample variance", "np.var(x)", "np.var(x, ddof=1)", "Defaults to ddof=0; biased for samples."),
        ("Broadcasting (N, 1) target against (N,) error", "pred - y_2d", "pred - y_2d.ravel()", "Creates (N, N) outer matrix instead of (N,)."),
        ("Scaling before train/test partition", "scaler.fit(X_all)", "scaler.fit(X_train)", "Severe data leakage into evaluation split."),
        ("Mutating input array in scaling function", "X -= mean", "X = X - mean", "Mutates caller scope memory buffer."),
        ("Bootstrap sampling without replacement", "rng.choice(x, replace=False)", "rng.choice(x, replace=True)", "Shuffles data with zero sampling variance."),
        ("Applying np.log to array containing zeros", "np.log(views)", "np.log1p(views)", "log(0) evaluates to -inf."),
        ("Assuming r ~ 0 implies statistical independence", "if abs(r) < 0.05: independent()", "check_nonlinear_dependence(x, y)", "Misses quadratic/periodic deterministic links."),
        ("Deleting outliers blindly", "data = data[~is_outlier]", "audit_outlier_validity(outliers)", "Destroys high-value VIP accounts."),
        ("Unweighted averaging of conversion rates", "p = (p1 + p2) / 2", "p = (c1 + c2) / (n1 + n2)", "Ignores sample size imbalance under H0."),
        ("Integer division truncation", "counts // totals", "counts.astype(float) / totals", "Silently truncates rates to zero."),
        ("Flattening 2D matrix during mean", "np.mean(X)", "np.mean(X, axis=0)", "Omission of axis collapses all features."),
        ("Inverting correlation rowvar default", "np.corrcoef(X)", "np.corrcoef(X, rowvar=False)", "Defaults to rowvar=True, returning (N, N)."),
        ("Filtering columns independently", "x1 = x1[~isnan(x1)]; x2 = x2[~isnan(x2)]", "mask = ~np.isnan(X).any(axis=1)", "Destroys row alignment across features."),
        ("Re-fitting scaling parameters on test set", "scaler.fit(X_test)", "scaler.transform(X_test)", "Test set must use frozen training statistics."),
        ("Division-by-zero on constant columns", "X / np.ptp(X)", "X / np.where(ptp==0, 1.0, ptp)", "Zero denominator produces NaNs."),
        ("Confusing standard deviation and standard error", "SE = std", "SE = std / np.sqrt(n)", "SE shrinks as 1/sqrt(n); std does not."),
        ("Misinterpreting confidence interval as Bayesian probability", "prob(mu in CI) == 0.95", "95% of constructed intervals contain mu", "Parameter is fixed; interval is random."),
        ("Using Student t-test on unequal variances", "t_test_equal_var(g1, g2)", "welch_ttest(g1, g2)", "Inflates Type I false alarm errors."),
        ("Assuming excess kurtosis of normal is 3", "kurt == 3.0", "excess_kurt == 0.0", "Standard kurtosis is 3; excess kurtosis is 0."),
        ("Normal CI on small skewed samples", "xbar +- 1.96 * SE", "bootstrap_ci(data)", "Produces negative bounds on positive variables."),
        ("Monte Carlo 10x precision sample scaling error", "N_new = N * 10", "N_new = N * 100", "Error decays as 1/sqrt(N); requires 100x samples."),
        ("Digitize overflow bin edge bug", "np.digitize(x, bins)", "np.clip(np.digitize(x, bins), 0, len(bins)-1)", "Values >= max_bin produce out-of-bounds index."),
        ("Pairwise distance dimension omission", "A - B", "A[:, None, :] - B[None, :, :]", "Fails broadcast shape compatibility."),
        ("Permutation test single group shuffling", "rng.permutation(treatment)", "rng.permutation(pooled_data)", "Must shuffle pooled data under null hypothesis."),
        ("Rolling window off-by-one boundary loss", "range(N - W)", "range(N - W + 1)", "Truncates the final window."),
        ("Passing 2D target matrix to Scikit-Learn", "model.fit(X, y_2d)", "model.fit(X, y_2d.ravel())", "Throws DataConversionWarning."),
        ("Creating arbitrary polynomial features without regularization", "poly(degree=5)", "poly(degree=2) + L2_penalty", "Causes combinatorial dimension explosion."),
        ("Ignoring multicollinearity condition number", "np.linalg.inv(X.T @ X)", "check_condition_number(X)", "Near-singular matrix produces wild coefficients."),
        ("Assuming Z-score is robust to extreme outliers", "z = (x - mean)/std", "z = 0.6745*(x - median)/MAD", "Mean/std are masked by extreme leverage points."),
        ("Using Euclidean distance on unscaled features", "dist(X_raw)", "dist(scale_standard(X_raw))", "Large magnitude features completely dominate."),
        ("Imputing test set with test medians", "X_te_imp = median(X_te)", "X_te_imp = median(X_tr)", "Test imputation must use training medians."),
        ("Using np.vectorize expecting C-speed", "np.vectorize(py_func)", "native_array_ops(x)", "np.vectorize runs slow Python loops."),
        ("Assuming p < 0.05 implies large business impact", "if p < 0.05: launch()", "check_cohens_d_and_roi()", "Big samples produce tiny meaningless p-values."),
        ("Applying linear encoding to cyclical hours", "feat = hour", "sin_h, cos_h = cyclical_encode(hour)", "Makes 23:00 and 00:00 appear 23 units apart."),
        ("Dividing ratio features without epsilon", "rev / clicks", "rev / (clicks + 1e-6)", "Divide-by-zero creates infinite gradients."),
        ("Dropping rows with missing target in test evaluation incorrectly", "evaluate(clean_X, all_y)", "evaluate(clean_X, clean_y)", "Dimension mismatch."),
        ("Using seed() instead of default_rng()", "np.random.seed(42)", "rng = np.random.default_rng(42)", "Legacy Mersenne Twister has thread/stream flaws."),
        ("Treating ordinal integers as continuous metrics", "mean(satisfaction_code)", "median(satisfaction_code)", "Ordinal codes do not possess equal metric distance."),
        ("Ignoring Simpson's Paradox in aggregated metrics", "r_all = corr(x, y)", "r_groups = [corr(x[g], y[g]) for g in groups]", "Pooled trend can reverse within sub-cohorts."),
        ("Calculating Gini coefficient without sorting/broadcasting", "nested_for_loops(x)", "vectorized_gini(x)", "Python loop is O(N^2) slow."),
        ("Assuming MinMax scaler preserves outlier spacing", "minmax(X)", "robust_scaler(X)", "MinMax compresses inlier data into tiny sliver."),
        ("Using biased sample variance in small-sample t-statistic", "s = np.std(x, ddof=0)", "s = np.std(x, ddof=1)", "Underestimates denominator SE."),
        ("Evaluating test metrics on training scaled bounds", "evaluate(X_train_scaled)", "evaluate(X_test_scaled)", "Evaluates model on training split."),
        ("Assuming Pearson r is invariant to non-linear monotonic transforms", "r(log(x), log(y)) == r(x, y)", "r changes; use Spearman for monotonic invariance", "Pearson is only invariant to linear scaling."),
        ("Assuming high correlation implies high R-squared in multivariate models", "r_single > 0.8", "fit_multivariate_regression()", "Collinearity among features suppresses marginal gain."),
        ("Using 1D boolean mask across 2D columns accidentally", "X[mask_cols]", "X[:, mask_cols]", "Omission of comma slices rows instead of columns."),
        ("Forgetting to check condition number before matrix inversion", "np.linalg.inv(A)", "np.linalg.pinv(A)", "Singular matrix crashes with LinAlgError."),
        ("Overwriting raw data during experiment iterations", "raw_data = transform(raw_data)", "clean_data = transform(raw_data.copy())", "Destroys raw telemetry for subsequent runs."),
        ("Failing to validate array dimensions at entry of pipeline", "def pipe(X): pass", "def pipe(X): validate_numeric_data(X)", "Allows corrupt data to propagate into production.")
    ]

    for idx, (title, bad, good, why) in enumerate(mistakes, 1):
        cells.append(('markdown', f"""#### Mistake {idx:02d}: {title}
* **Anti-Pattern (Bad):** `{bad}`
* **Production Standard (Good):** `{good}`
* **Root Cause & Impact:** {why}
"""))

    # Section 64: Comprehensive Cheat Sheet
    cells.append(('markdown', """## 64. The Ultimate Day 36 Industrial Cheat Sheet (32 Core Topics)

| # | Topic | Purpose | Mathematical Formula | Pure NumPy Implementation | Strategic Warning |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | **Sample Mean** | Central tendency | $\\bar{x} = \\frac{1}{n}\\sum x_i$ | `np.mean(x)` or `np.nanmean(x)` | Heavily distorted by outliers. |
| 2 | **Sample Median** | Robust center | $Q_2 = x_{(n+1)/2}$ | `np.median(x)` or `np.nanmedian(x)` | 50% breakdown point resistance. |
| 3 | **Sample Variance** | Dispersion | $s^2 = \\frac{1}{n-1}\\sum (x - \\bar{x})^2$ | `np.var(x, ddof=1)` | Default `ddof=0` is biased! |
| 4 | **Sample Std Dev** | Standard spread | $s = \\sqrt{s^2}$ | `np.std(x, ddof=1)` | Same units as original feature. |
| 5 | **IQR** | Middle 50% spread | $Q_3 - Q_1$ | `np.percentile(x, 75) - np.percentile(x, 25)` | Robust to extreme outliers. |
| 6 | **Percentiles** | Order cutoffs | $P_p = x_{p \\cdot n}$ | `np.percentile(x, [10, 50, 90])` | Distribution-free thresholds. |
| 7 | **Quantiles** | Scaled order cutoffs| $q \\in [0, 1]$ | `np.quantile(x, [0.1, 0.5, 0.9])` | Equivalent to percentile / 100. |
| 8 | **Z-Score** | Std deviations from mean | $z = \\frac{x - \\mu}{\\sigma}$ | `(x - np.mean(x)) / np.std(x, ddof=1)` | Vulnerable to masking effect. |
| 9 | **IQR Fences** | Non-parametric bounds | $[Q_1 - 1.5\\text{IQR}, Q_3 + 1.5\\text{IQR}]$ | Vectorized comparison | Detection $\\neq$ automatic removal! |
| 10 | **MAD** | Median absolute dev | $\\text{median}(\\|x - \\tilde{x}\\|)$ | `np.median(np.abs(x - np.median(x)))` | Normal scale: $1.4826 \\times \\text{MAD}$. |
| 11 | **Modified Z-Score** | Robust outlier score | $M_i = \\frac{0.6745(x - \\tilde{x})}{\\text{MAD}}$ | Vectorized formula | Threshold typically $|M| > 3.5$. |
| 12 | **Skewness** | Asymmetry of mass | $m_3 / m_2^{1.5}$ | `calculate_skewness(x)` | Positive: Mean > Median. |
| 13 | **Excess Kurtosis** | Tail fatness / risk | $m_4 / m_2^2 - 3$ | `calculate_kurtosis(x, excess=True)` | > 0: Leptokurtic (Black swans). |
| 14 | **Covariance** | Joint variability | $\\frac{1}{n-1}\\sum (x - \\bar{x})(y - \\bar{y})$ | `np.cov(X, rowvar=False)` | Preserves units; scale-dependent. |
| 15 | **Correlation** | Standardized linear link| $r = \\frac{\\text{Cov}(X, Y)}{s_X s_Y}$ | `np.corrcoef(X, rowvar=False)` | Bounded $[-1, 1]$; linear only! |
| 16 | **Spearman Rank** | Monotonic link | $\\text{corr}(\\text{rank}(X), \\text{rank}(Y))$ | `spearman_rank_corr(x, y)` | Immune to non-linear power laws. |
| 17 | **Standardization** | Scale to $\\mu=0, \\sigma=1$ | $z = (x - \\mu) / \\sigma$ | `standardize(X_tr, X_te)` | Learn parameters on train only! |
| 18 | **Min-Max Scaling** | Scale to $[0, 1]$ | $(x - x_{\\min}) / (x_{\\max} - x_{\\min})$ | `minmax_scale(X_tr, X_te)` | Vulnerable to extreme outliers. |
| 19 | **Robust Scaling** | Scale by median/IQR | $(x - Q_2) / \\text{IQR}$ | `robust_scale(X_tr, X_te)` | Resists outlier distortion. |
| 20 | **Log1p Transform** | Compress right skew | $\\ln(1 + x)$ | `np.log1p(x)` | Safe for non-negative zeros. |
| 21 | **Binning** | Continuous $\\to$ Ordinal | Interval discretization | `np.digitize(x, bins)` | Loss of numerical granularity. |
| 22 | **Ranking** | Continuous $\\to$ Rank | Ordinal positions | `np.argsort(np.argsort(x))` | Normalized rank in $[0, 1]$. |
| 23 | **$L_2$ Normalization** | Unit Euclidean norm | $\\mathbf{x} / \\|\\mathbf{x}\\|_2$ | `X / np.linalg.norm(X, axis=1, keepdims=True)` | Crucial for embeddings & cosine. |
| 24 | **Standard Error** | Sampling mean spread | $\\sigma / \\sqrt{n}$ | `s / np.sqrt(n)` | Shrinks as $1/\\sqrt{n}$. |
| 25 | **Confidence Interval**| Frequentist bound | $\\bar{x} \\pm z^* \\cdot \\text{SE}$ | `xbar + np.array([-1, 1])*1.96*SE` | Normal approx requires $n \\ge 30$. |
| 26 | **Bootstrap CI** | Non-parametric bounds| Empirical percentiles | `bootstrap_statistic(x)` | Sample WITH replacement! |
| 27 | **One-Sample t-Test** | Compare vs baseline | $t = (\\bar{x} - \\mu_0) / \\text{SE}$ | `one_sample_ttest(x, mu0)` | Two-tailed p-value calculation. |
| 28 | **Welch's t-Test** | Compare two cohorts | $t = \\Delta / \\sqrt{s_1^2/n_1 + s_2^2/n_2}$| `two_sample_comparison(a, b)` | Robust to unequal variances. |
| 29 | **Cohen's d** | Practical effect size | $\\Delta / s_{\\text{pooled}}$ | `cohens_d(a, b)` | $0.2$=small, $0.5$=med, $0.8$=large. |
| 30 | **Monte Carlo Pi** | Stochastic geometry | $\\pi \\approx 4 (N_{\\text{in}} / N)$ | Vectorized coordinate testing | Error decays as $O(1/\\sqrt{N})$. |
| 31 | **Train/Test Split** | Prevent data leakage | Index partitioning | `train_test_pipeline(X, y)` | Shuffle before splitting. |
| 32 | **Validation Gate** | Data health integrity | Dimensionality/NaN checks | `validate_numeric_data(X)` | Gate before model ingestion. |
"""))

    return cells
