"""part02_histogram_learning.py
Week 10 Day 70 - Part 02: Section 2 Histogram-Based Learning & Feature Binning
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 2 Explanation and Math
    md_sec2 = """# Section 2 — Histogram-Based Learning and Feature Binning

## 2.1 The Split-Finding Computational Bottleneck

In standard decision trees and early GBDT algorithms (e.g., standard `GradientBoostingRegressor` in scikit-learn), finding the optimal split on a continuous feature $X_j$ requires:
1. Sorting all $N$ training instances based on feature $X_j$: $\\mathcal{O}(N \\log N)$.
2. Iterating through all $N-1$ adjacent midpoints as candidate split thresholds.
3. Calculating the split gain for each candidate threshold: $\\mathcal{O}(N)$.

For a dataset with $d$ features and $N$ samples, constructing a tree with $D$ levels requires:

$$
\\text{Complexity (Exact Pre-sorted)} = \\mathcal{O}(d \\cdot N \\log N + D \\cdot d \\cdot N)
$$

When $N$ scales into hundreds of thousands or millions of observations, sorting every feature consumes enormous CPU cycles and causes severe cache thrashing because memory access is non-contiguous.

---

## 2.2 Mathematical Formulation of Histogram Binning

Histogram-based algorithms (LightGBM, scikit-learn `HistGradientBoosting`, XGBoost `hist` tree method, CatBoost) discretize continuous floating-point features into $K$ discrete integer bins (typically $K = 256$, which fits compactly into an 8-bit unsigned integer `uint8`):

$$
b: \\mathbb{R} \\to \\{0, 1, 2, \\dots, K-1\\}
$$

Let the sorted unique values of continuous feature $X_j$ be partitioned by $K-1$ cut points (bin edges) $E_j = \\{e_{j, 1}, e_{j, 2}, \\dots, e_{j, K-1}\\}$ such that:

$$
b(x_{i, j}) = 
\\begin{cases}
0, & \\text{if } x_{i, j} < e_{j, 1} \\\\
k, & \\text{if } e_{j, k} \\le x_{i, j} < e_{j, k+1} \\quad (1 \\le k < K-1) \\\\
K-1, & \\text{if } x_{i, j} \\ge e_{j, K-1}
\\end{cases}
$$

The cut points $e_{j, k}$ are chosen during preprocessing using **empirical quantiles** so that each bin contains roughly an equal number of training samples (quantile binning).

---

## 2.3 Gradient and Hessian Accumulation in Bins

Once features are discretized into bins, finding the best split no longer requires sorting individual samples! Instead, the algorithm constructs a **histogram** of first-order gradients $G$ and second-order Hessians $H$ for each bin:

$$
G_{k} = \\sum_{i \\in R, b(x_{i, j}) = k} g_i, \\quad H_{k} = \\sum_{i \\in R, b(x_{i, j}) = k} h_i
$$

Constructing this histogram across all $N$ samples at a node requires only a single sequential pass:

$$
\\text{Histogram Construction Time} = \\mathcal{O}(N)
$$

Once the histogram is constructed, evaluating all $K-1$ candidate split points takes only:

$$
\\text{Split Search Time} = \\mathcal{O}(K)
$$

Because $K \\le 256$ is a small constant, searching $K$ candidate thresholds is effectively $\\mathcal{O}(1)$ with respect to sample size $N$!

Furthermore, candidate split evaluations use efficient **cumulative prefix sums**:

$$
G_L(k) = \\sum_{m=0}^{k} G_m, \\quad H_L(k) = \\sum_{m=0}^{k} H_m
$$
$$
G_R(k) = G_{\\text{Parent}} - G_L(k), \\quad H_R(k) = H_{\\text{Parent}} - H_L(k)
$$

The split gain for bin threshold $k$ is calculated in constant time:

$$
\\text{Gain}(k) = \\frac{1}{2} \\left[ \\frac{G_L(k)^2}{H_L(k) + \\lambda} + \\frac{G_R(k)^2}{H_R(k) + \\lambda} - \\frac{G_P^2}{H_P + \\lambda} \\right] - \\gamma
$$

---

## 2.4 The Histogram Subtraction Trick

Another breakthrough in histogram algorithms is the **histogram subtraction trick**. In any binary tree node, once the histogram for the parent node and one of its child nodes (e.g., the left child) is known, the sibling's histogram (the right child) can be obtained by element-wise subtraction:

$$
G_{R, k} = G_{\\text{Parent}, k} - G_{L, k}, \\quad H_{R, k} = H_{\\text{Parent}, k} - H_{L, k}
$$

This halves the histogram construction time at every split depth! The algorithm only builds histograms for the child with fewer samples ($\mathcal{O}(N_{\\text{small}})$) and obtains the larger child's histogram in $\\mathcal{O}(K)$ subtraction steps.

---

## 2.5 Memory Compression: The 8-Bit Advantage

In traditional boosting, each feature value is stored as a 32-bit (`float32`, 4 bytes) or 64-bit (`float64`, 8 bytes) floating-point number.
With $K = 256$ bins, each feature value is stored as an 8-bit unsigned integer (`uint8`, 1 byte):

$$
\\text{Memory Reduction} = \\frac{8 \\text{ bytes}}{1 \\text{ byte}} = 8\\times \\text{ compression (vs float64)}
$$

On a dataset with 5,000,000 rows and 100 features:
- `float64`: $5\\text{M} \\times 100 \\times 8 \\text{ bytes} = 4.0 \\text{ GB}$
- `uint8` bins: $5\\text{M} \\times 100 \\times 1 \\text{ byte} = 0.5 \\text{ GB}$ (fits entirely into CPU L3 cache!)

Let us implement an educational quantile binning procedure in Python and visualize the resulting distribution.
"""
    cells.append(("markdown", md_sec2))

    # Code Cell 2: Educational Histogram Binning Implementation & Visualization
    code_binning = """# Code Cell 2: Educational Histogram Quantile Binning & Visual Comparison
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def educational_quantile_binning(feature_values, n_bins=8):
    '''
    Discretizes a continuous 1D numeric array into n_bins quantile-based bins.
    
    Parameters:
    -----------
    feature_values : np.ndarray
        Continuous 1D array of numeric values.
    n_bins : int
        Number of discrete bins (e.g. 8 for illustration, 256 for production).
        
    Returns:
    --------
    bin_indices : np.ndarray
        Array of discrete integer bin assignments (0 to n_bins - 1).
    bin_edges : np.ndarray
        Computed quantile boundaries separating bins.
    '''
    # Compute quantile cut points (excluding 0% and 100% edges)
    quantiles = np.linspace(0, 1, n_bins + 1)[1:-1]
    bin_edges = np.quantile(feature_values, quantiles)
    # Digitize assigns values into bins [0, n_bins-1]
    bin_indices = np.digitize(feature_values, bin_edges)
    return bin_indices, bin_edges

# Generate synthetic continuous feature with skew and multimodal clusters
np.random.seed(GLOBAL_SEED)
N_SAMPLES = 2000
raw_feature = np.concatenate([
    np.random.normal(loc=20.0, scale=4.0, size=int(N_SAMPLES * 0.4)),
    np.random.normal(loc=45.0, scale=8.0, size=int(N_SAMPLES * 0.6))
])

# Discretize into 16 bins for clear educational visibility
N_BINS = 16
binned_indices, cut_points = educational_quantile_binning(raw_feature, n_bins=N_BINS)

print("=" * 80)
print(f"HISTOGRAM BINNING AUDIT ({N_SAMPLES} samples discretized into {N_BINS} bins)")
print("=" * 80)
print(f"Raw Continuous Feature: Min = {raw_feature.min():.2f}, Max = {raw_feature.max():.2f}")
print(f"Total Unique Continuous Values: {len(np.unique(raw_feature))}")
print(f"Total Candidate Thresholds (Exact Split): {len(np.unique(raw_feature)) - 1}")
print(f"Total Candidate Thresholds (Histogram Split): {N_BINS - 1}")
print(f"Candidate Search Reduction Factor: {(len(np.unique(raw_feature)) - 1) / (N_BINS - 1):.1f}x fewer candidates!")
print("-" * 80)

# Display sample of bin assignments
df_bin_sample = pd.DataFrame({
    'Raw Continuous Value': raw_feature[:8].round(3),
    'Assigned Bin Index': binned_indices[:8]
})
print("First 8 Sample Observations and Assigned Bin Indices:")
print(df_bin_sample.to_string(index=False))

# Plot Before vs After Binning Distribution
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: Raw Continuous Distribution with Bin Edges
ax1.hist(raw_feature, bins=50, alpha=0.7, density=True, edgecolor='black')
for edge in cut_points:
    ax1.axvline(edge, color='red', linestyle='--', alpha=0.6, linewidth=1.2)
ax1.set_title("1. Continuous Feature Distribution with 16 Quantile Cut-Points")
ax1.set_xlabel("Continuous Feature Value")
ax1.set_ylabel("Density")
ax1.grid(True, alpha=0.3)

# Subplot 2: Discretized Bin Frequency Histogram
bin_counts = np.bincount(binned_indices, minlength=N_BINS)
ax2.bar(range(N_BINS), bin_counts, edgecolor='black', alpha=0.7)
ax2.set_title("2. Uniform Observation Count per Quantile Bin (uint8)")
ax2.set_xlabel("Discrete Bin Index (0 to 15)")
ax2.set_ylabel("Observation Frequency")
ax2.set_xticks(range(N_BINS))
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_binning))

    # Markdown Cell 2: Interpretation of Histogram Binning
    md_interp = """### Interpretation of Histogram Binning Results

1. **Massive Reduction in Candidate Split Evaluations:**
   In the raw continuous feature, there are $2,000$ unique floating-point numbers requiring $1,999$ candidate split evaluations per node. After quantile binning into $16$ bins, there are exactly $15$ candidate thresholds. That represents a **$133.3\\times$ reduction** in split evaluations on this single feature alone! In production with $K = 256$ bins, even a dataset with $10,000,000$ observations evaluates at most $255$ split thresholds per feature.
2. **Quantile Balance:**
   As shown in Subplot 2, quantile-based bin edges distribute sample observations evenly across all bins ($\sim 125$ samples per bin). This prevents sparse outlier values from dominating empty bins, ensuring robust statistical estimation of leaf weights.
3. **Implicit Regularization Effect:**
   Discretizing continuous features into $K = 256$ bins acts as an effective implicit regularizer. Slight variations and measurement noise in the continuous feature space are grouped into the same bin, preventing trees from memorizing micro-fluctuations in training data.
"""
    cells.append(("markdown", md_interp))

    return cells
