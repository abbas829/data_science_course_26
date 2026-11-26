"""
part07_independent_challenges.py - Section 57: 25 Independent Challenges for Week 6 Day 36
Covers 3 Tiers: Intermediate (10), Advanced (10), Expert (5).
Presented as unassisted student workspaces; full reference solutions provided in Part 11.
"""

def get_cells():
    cells = []

    cells.append(('markdown', """## 57. 25 Independent Engineering Challenges

These 25 challenges test your statistical intuition, algorithmic reasoning, and vectorized implementation skills under zero-assistance conditions.
They are graded across three industrial skill tiers:
* **Intermediate (Challenges 1–10):** Robust summary statistics, non-parametric spreads, and custom transformations.
* **Advanced (Challenges 11–20):** High-performance simulation, kernel estimation, variance reduction, and streaming statistics.
* **Expert (Challenges 21–25):** Production statistical learning primitives, SMOTE oversampling, whitening transforms, and $BC_a$ bootstrap inference.

*Full verified reference solutions are documented in Section 67.*

---
### Intermediate Challenges (1–10)
"""))

    challenges = [
        # Intermediate
        (1, "Intermediate", "Vectorized Inter-Quartile Mean (IQM)",
         "Compute the mean of observations strictly lying between Q1 (25th percentile) and Q3 (75th percentile), inclusive of bounds.",
         "Input: 1D array `x`. Output: Scalar float IQM.",
         "def interquartile_mean(x):\n    # TODO: Implement IQM\n    pass"),

        (2, "Intermediate", "Mean Absolute Deviation from the Mean (MD)",
         "Implement the classical Mean Absolute Deviation: $MD = \\frac{1}{n} \\sum |x_i - \\bar{x}|$ and compare against sample standard deviation.",
         "Input: 1D array `x`. Output: Tuple `(md, std, ratio)`.",
         "def mean_absolute_deviation(x):\n    # TODO: Implement MD\n    pass"),

        (3, "Intermediate", "Normalized Shannon Diversity Index for Categorical Codes",
         "Calculate the normalized Shannon equitability index: $E = \\frac{-\\sum p_i \\ln(p_i)}{\\ln(K)}$, where $K$ is the count of unique categories.",
         "Input: 1D integer array `categories`. Output: Float $E \\in [0, 1]$.",
         "def shannon_equitability(categories):\n    # TODO: Implement Equitability\n    pass"),

        (4, "Intermediate", "Percentile Rank Matching Function",
         "Given a baseline array `ref` and query points `queries`, return the percentile rank $[0, 100]$ of each query point relative to the baseline without loops.",
         "Input: 1D arrays `ref`, `queries`. Output: 1D float array of ranks.",
         "def percentile_rank_query(ref, queries):\n    # TODO: Implement vectorized ranking\n    pass"),

        (5, "Intermediate", "Rolling Quantile Spread Calculation",
         "Compute rolling IQR ($Q_3 - Q_1$) across a 1D continuous array over a sliding window of size $W = 20$.",
         "Input: 1D array `x`, window `W=20`. Output: 1D array of rolling IQRs.",
         "def rolling_iqr(x, W=20):\n    # TODO: Implement rolling IQR\n    pass"),

        (6, "Intermediate", "Two-Sample Pooled Variance with NaN Masking",
         "Compute the pooled sample variance $s_{\\text{pooled}}^2 = \\frac{(n_1-1)s_1^2 + (n_2-1)s_2^2}{n_1+n_2-2}$ from two arrays that may contain `np.nan` entries.",
         "Input: Two 1D arrays `a`, `b`. Output: Scalar float pooled variance.",
         "def pooled_variance_masked(a, b):\n    # TODO: Implement masked pooled variance\n    pass"),

        (7, "Intermediate", "Vectorized Min-Max Scale Inversion",
         "Given an array scaled to $[0, 1]$ and the original $(x_{\\min}, x_{\\max})$ vectors, reconstruct the original unscaled values bit-for-bit.",
         "Input: Scaled array `X_scaled`, `x_min`, `x_max`. Output: Reconstructed array `X_orig`.",
         "def inverse_minmax(X_scaled, x_min, x_max):\n    # TODO: Reconstruct original array\n    pass"),

        (8, "Intermediate", "Frequency-Weighted Median in Pure NumPy",
         "Given values `v = [10, 20, 30]` and integer counts `w = [2, 5, 1]`, compute the weighted median without using `np.repeat` to allocate full arrays.",
         "Input: Sorted 1D values `v`, 1D weights `w`. Output: Float weighted median.",
         "def weighted_median(values, weights):\n    # TODO: Compute weighted median via cumulative weights\n    pass"),

        (9, "Intermediate", "Detecting Multimodal Jumps in Sorted Sequences",
         "Find indices where the second derivative of the sorted empirical distribution exceeds $3\\times$ the median gap, indicating multi-modal clustering.",
         "Input: 1D continuous array `x`. Output: Array of jump indices.",
         "def detect_distribution_jumps(x):\n    # TODO: Find modal gaps\n    pass"),

        (10, "Intermediate", "Chunked Pairwise Euclidean Distance Matrix",
         "Calculate pairwise Euclidean distances between two large matrices $A \\in \\mathbb{R}^{M \\times D}$ and $B \\in \\mathbb{R}^{N \\times D}$ in chunks of size 500 to avoid OOM errors.",
         "Input: Matrices `A`, `B`, `chunk_size=500`. Output: Distance matrix `D`.",
         "def chunked_euclidean_distances(A, B, chunk_size=500):\n    # TODO: Implement chunked distance computation\n    pass"),

        # Advanced
        (11, "Advanced", "Vectorized Gaussian Kernel Density Estimator",
         "Implement a 1D Gaussian KDE from scratch: $\\hat{f}(x) = \\frac{1}{n h \\sqrt{2\\pi}} \\sum \\exp\\left(-\\frac{(x - x_i)^2}{2 h^2}\\right)$ with automatic Silverman bandwidth rule.",
         "Input: Data `x`, evaluation grid `grid`. Output: Estimated density array.",
         "def gaussian_kde_1d(x, grid):\n    # TODO: Implement pure NumPy 1D KDE\n    pass"),

        (12, "Advanced", "Robust Ellipsoid Outlier Envelope (Bivariate MCD Concept)",
         "Compute a robust bivariate scatter ellipse using the 75% determinant-minimizing central subset, returning outlier flags for the remaining 25%.",
         "Input: 2D array `X` of shape `(N, 2)`. Output: Boolean outlier mask.",
         "def robust_ellipsoid_mcd(X):\n    # TODO: Implement robust bivariate ellipse filter\n    pass"),

        (13, "Advanced", "Quantile-Stratified Continuous K-Fold Splitter",
         "Split continuous target $y$ into $K$ cross-validation folds such that the distribution of $y$ within each fold matches the global target distribution.",
         "Input: Feature matrix `X`, continuous target `y`, `K=5`. Output: List of `(train_idx, val_idx)`.",
         "def stratified_continuous_kfold(X, y, k=5):\n    # TODO: Implement continuous quantile stratification\n    pass"),

        (14, "Advanced", "Empirical Copula Transformation",
         "Transform a 2D correlated matrix $(X_1, X_2)$ into its empirical copula $(U_1, U_2) \\in [0, 1]^2$ using uniform marginal probability integral transforms.",
         "Input: 2D matrix `X`. Output: Copula matrix `U` with uniform marginals.",
         "def empirical_copula(X):\n    # TODO: Transform to empirical copula\n    pass"),

        (15, "Advanced", "Jackknife-After-Bootstrap Diagnostic",
         "Measure the influence of each original observation $i$ on the bootstrap standard error estimate using the Jackknife-after-bootstrap algorithm.",
         "Input: 1D array `x`, bootstrap iterations `B=1000`. Output: 1D array of influence values.",
         "def jackknife_after_bootstrap(x, B=1000):\n    # TODO: Implement Jackknife-after-bootstrap\n    pass"),

        (16, "Advanced", "Vectorized Exact Permutation Matrix Generator",
         "Generate all $N!$ row permutations of an array of length $N \\le 7$ using pure NumPy array index manipulation without `itertools`.",
         "Input: Integer $N \\le 7$. Output: 2D array of shape `(N!, N)`.",
         "def exact_permutations(n):\n    # TODO: Vectorized permutation matrix\n    pass"),

        (17, "Advanced", "Monte Carlo Option Pricing with Antithetic Variates",
         "Price a European Call Option under Black-Scholes using Monte Carlo with antithetic variates ($Z$ and $-Z$) to cut simulation variance in half.",
         "Input: $S_0, K, T, r, \\sigma, N$. Output: Tuple `(price, standard_error)`.",
         "def mc_option_antithetic(S0, K, T, r, sigma, N=100000):\n    # TODO: Antithetic Monte Carlo option pricer\n    pass"),

        (18, "Advanced", "Vectorized Markov Chain State Transition Matrix",
         "Given a discrete sequence of user states (e.g. $[0, 1, 0, 2, 1, 1, 2]$), construct the empirical row-stochastic transition probability matrix $P_{ij}$.",
         "Input: 1D integer state sequence `states`. Output: 2D transition matrix `P`.",
         "def empirical_markov_matrix(states):\n    # TODO: Transition probability matrix\n    pass"),

        (19, "Advanced", "Vectorized Isolation Forest Splitting Path Estimator",
         "Implement the average random partition depth heuristic: given 1D feature `x`, calculate average splits required to isolate each point.",
         "Input: 1D array `x`, number of trees `n_trees=100`. Output: Array of isolation depth scores.",
         "def isolation_depth_1d(x, n_trees=100):\n    # TODO: Isolation tree depth estimator\n    pass"),

        (20, "Advanced", "Online Welford Streaming Mean and Variance Algorithm",
         "Implement an online accumulator class `OnlineStats` that ingests one sample at a time and maintains exact sample mean and variance with $O(1)$ memory.",
         "Methods: `update(val)`, `get_mean()`, `get_var()`, `get_count()`.",
         "class OnlineStats:\n    # TODO: Implement Welford's streaming accumulator\n    pass"),

        # Expert
        (21, "Expert", "High-Dimensional ZCA Mahalanobis Whitening Transform",
         "Implement Zero-Phase Component Analysis (ZCA) whitening: $X_{\\text{white}} = (X - \\mu) V \\Lambda^{-1/2} V^T$ such that $\\text{Cov}(X_{\\text{white}}) = I$.",
         "Input: Matrix `X`. Output: Whitened matrix `X_white`.",
         "def zca_whitening(X, eps=1e-5):\n    # TODO: Implement ZCA whitening transform\n    pass"),

        (22, "Expert", "Bootstrap Bias-Corrected and Accelerated ($BC_a$) Interval",
         "Implement the $BC_a$ bootstrap confidence interval with acceleration parameter $a$ computed via jackknife and bias-correction factor $z_0$.",
         "Input: Data `x`, statistic function `stat_func`, `ci=95`. Output: Tuple `(ci_low, ci_high)`.",
         "def bca_bootstrap_interval(x, stat_func=np.mean, B=2000, ci=95):\n    # TODO: Implement BCa bootstrap interval\n    pass"),

        (23, "Expert", "Non-Parametric Two-Sample Energy Distance Metric",
         "Implement the statistical energy distance $D^2(P, Q) = 2 \\mathbb{E}\\|X - Y\\| - \\mathbb{E}\\|X - X'\\| - \\mathbb{E}\\|Y - Y'\\|$ between two high-dimensional distributions.",
         "Input: Matrices `X` $(N \\times D)$, `Y` $(M \\times D)$. Output: Scalar energy distance.",
         "def energy_distance_2sample(X, Y):\n    # TODO: Vectorized energy distance\n    pass"),

        (24, "Expert", "Pure NumPy L2-Regularized Mini-Batch Logistic Regression",
         "Build a production-grade Logistic Regression classifier in pure NumPy with binary cross-entropy loss, vectorized sigmoid, L2 regularization, and gradient descent.",
         "Class: `NumPyLogisticRegression` with `fit(X, y)` and `predict_proba(X)`.",
         "class NumPyLogisticRegression:\n    # TODO: Pure NumPy Logistic Classifier\n    pass"),

        (25, "Expert", "Vectorized SMOTE (Synthetic Minority Over-sampling Technique)",
         "Implement the SMOTE algorithm in pure NumPy: for each minority point, locate its $k$-nearest minority neighbors, choose one at random, and synthesize a new point along the segment.",
         "Input: Minority matrix `X_min`, number of synthetic samples `n_samples`, `k=5`. Output: Synthetic matrix `X_synth`.",
         "def smote_oversample(X_min, n_samples, k=5):\n    # TODO: Pure NumPy SMOTE oversampler\n    pass")
    ]

    for num, diff, title, prob, specs, starter in challenges:
        cells.append(('markdown', f"""#### Challenge {num}: {title}
* **Difficulty Tier:** {diff}
* **Specification:** {prob}
* **I/O Contract:** {specs}
"""))
        workspace_code = f"# [Independent Challenge Workspace {num:02d}]\n# {title}\n{starter}\n"
        cells.append(('code', workspace_code))

    return cells
