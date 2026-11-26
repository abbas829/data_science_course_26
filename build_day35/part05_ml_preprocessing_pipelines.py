"""
part05_ml_preprocessing_pipelines.py - Sections 48 to 60 for Week 6 Day 35
"""

def get_cells():
    cells = []

    # 48. Memory-Aware Pairwise Distance
    cells.append(('markdown', """## 48. Memory-Aware Pairwise Distances: Chunking & Batching

### 1. The Quadratic Memory Wall: $O(N^2)$
In large-scale clustering (e.g. $k$-Means, DBSCAN) or $k$-Nearest Neighbors, calculating distances between $N = 100,000$ points produces an $N \\times N$ matrix with $10^{10}$ floats:
$$\\text{Memory} = 10^{10} \\times 8\\text{ bytes} = 80\\text{ GB RAM!}$$
Attempting this causes an immediate out-of-memory crash.

### 2. The Solution: Row Chunking
Instead of materializing the entire matrix at once, we compute pairwise distances in **chunks of rows** (e.g. 5,000 points at a time).
Each chunk requires only $\\approx 4\\text{ GB}$ of scratchpad RAM, processes via fast BLAS matrix operations, and is discarded or aggregated incrementally.
"""))

    cells.append(('code', """# Memory-Aware Chunked Pairwise Distance Computation
def chunked_pairwise_distances(X, Y, chunk_size=500):
    \"\"\"
    Computes pairwise Euclidean distances between X (N x D) and Y (M x D) in memory-bounded row chunks.
    \"\"\"
    N = X.shape[0]
    M = Y.shape[0]
    # Pre-calculate squared norms
    X_sq = np.sum(X ** 2, axis=1, keepdims=True) # (N, 1)
    Y_sq = np.sum(Y ** 2, axis=1, keepdims=True) # (M, 1)

    # For demonstration, compute nearest neighbor distance per query point without storing full NxM
    min_distances = np.empty(N, dtype=np.float64)

    for i in range(0, N, chunk_size):
        end_idx = min(i + chunk_size, N)
        X_chunk = X[i:end_idx]
        X_sq_chunk = X_sq[i:end_idx]

        # Dot product for chunk: (chunk_size x D) @ (D x M) -> (chunk_size x M)
        dists_chunk_sq = X_sq_chunk + Y_sq.T - 2.0 * (X_chunk @ Y.T)
        dists_chunk = np.sqrt(np.maximum(dists_chunk_sq, 0.0))

        # Extract nearest neighbor distance for this chunk
        min_distances[i:end_idx] = np.min(dists_chunk, axis=1)

    return min_distances

# Test chunked calculation on 1,500 points
X_samples = rng.normal(size=(1500, 10))
nn_dists = chunked_pairwise_distances(X_samples, X_samples, chunk_size=500)
print(f"Calculated Nearest Neighbor Distances for {len(nn_dists):,} points in bounded chunks.")
print(f"Mean Nearest Neighbor Distance: {np.mean(nn_dists):.4f}")
"""))

    # 49. Standardization from Scratch
    cells.append(('markdown', """## 49. Industrial Feature Standardization from Scratch

### 1. Mathematical Formulation
For each feature column $j$ in feature matrix $X$:
$$z_{i, j} = \\frac{X_{i, j} - \\mu_j}{\\sigma_j + \\epsilon}$$
Where $\\epsilon = 10^{-8}$ is a tiny numerical stability constant preventing division by zero on constant features.
"""))

    cells.append(('code', """# Industrial Standardization Function
def standardize_features(X, eps=1e-8):
    \"\"\"
    Centers features to mean=0 and scales to unit variance=1 along axis=0.
    Handles zero-variance columns safely.
    \"\"\"
    mu = np.mean(X, axis=0)
    sigma = np.std(X, axis=0)

    # Replace zero standard deviation with 1.0 to prevent division by zero
    safe_sigma = np.where(sigma == 0, 1.0, sigma)

    X_scaled = (X - mu) / safe_sigma
    return X_scaled, mu, sigma

# Verification
raw_X = np.array([
    [10.0, 500.0, 5.0],
    [20.0, 300.0, 5.0],  # Feature 2 is CONSTANT (zero variance!)
    [30.0, 700.0, 5.0],
    [40.0, 400.0, 5.0]
])

X_std, means, stds = standardize_features(raw_X)
print("Standardized Features:\\n", np.round(X_std, 3))
print("Column Means (approx 0):", np.round(X_std.mean(axis=0), 4))
print("Column Stds  (approx 1):", np.round(X_std.std(axis=0), 4))
"""))

    # 50. Min-Max Scaling from Scratch
    cells.append(('markdown', """## 50. Industrial Min-Max Normalization from Scratch

### 1. Mathematical Formulation
Rescales feature columns into a specified interval $[a, b]$ (default $[0, 1]$):
$$x_{\\text{norm}} = \\frac{x - x_{\\min}}{x_{\\max} - x_{\\min}}$$
Handling constant columns where $x_{\\max} = x_{\\min}$ without producing `NaN`.
"""))

    cells.append(('code', """# Industrial Min-Max Scaling Function
def minmax_scale_features(X, feature_range=(0.0, 1.0)):
    \"\"\"
    Rescales features into feature_range [min_val, max_val] along axis=0.
    \"\"\"
    low, high = feature_range
    f_min = np.min(X, axis=0)
    f_max = np.max(X, axis=0)
    f_range = f_max - f_min

    # Prevent division by zero on constant columns
    safe_range = np.where(f_range == 0, 1.0, f_range)

    X_scaled = (X - f_min) / safe_range
    # Scale to desired range
    X_scaled = X_scaled * (high - low) + low
    return X_scaled, f_min, f_max

X_minmax, _, _ = minmax_scale_features(raw_X)
print("Min-Max Scaled Features [0, 1]:\\n", np.round(X_minmax, 3))
"""))

    # 51. Robust Scaling
    cells.append(('markdown', """## 51. Robust Feature Scaling with Median & IQR

### 1. Explanation: The Outlier Vulnerability
When a dataset contains severe outliers, both the sample mean $\\mu$ and sample variance $\\sigma$ become heavily biased.
**Robust Scaling** uses median and Interquartile Range (IQR), which are resistant to extreme anomalies:
$$x_{\\text{robust}} = \\frac{x - \\text{median}(x)}{\\text{IQR}(x)} = \\frac{x - Q_2}{Q_3 - Q_1}$$
"""))

    cells.append(('code', """# Robust Feature Scaling Function
def robust_scale_features(X):
    \"\"\"
    Scales features using median and Interquartile Range (IQR = Q75 - Q25).
    \"\"\"
    q25 = np.percentile(X, 25, axis=0)
    q50 = np.median(X, axis=0)
    q75 = np.percentile(X, 75, axis=0)
    iqr = q75 - q25

    safe_iqr = np.where(iqr == 0, 1.0, iqr)
    X_scaled = (X - q50) / safe_iqr
    return X_scaled, q50, iqr

# Dataset with an extreme outlier (10,000 in feature 0)
outlier_data = np.array([
    [10.0, 20.0],
    [12.0, 22.0],
    [11.0, 19.0],
    [10_000.0, 21.0], # SEVERE OUTLIER!
    [13.0, 24.0]
])

X_robust, medians, iqrs = robust_scale_features(outlier_data)
print("Robust Scaled Data (Outlier isolated without distorting standard rows):\\n", np.round(X_robust, 2))
"""))

    # 52. Correlation from Scratch
    cells.append(('markdown', """## 52. Pearson Correlation Matrix from Scratch

### 1. Mathematical Derivation
The correlation matrix $R$ for standardized features $Z$ is simply the normalized inner product:
$$R = \\frac{1}{N - 1} Z^T Z$$
Where $Z = \\frac{X - \\bar{X}}{\\sigma_X}$ using sample standard deviation ($ddof=1$).
"""))

    cells.append(('code', """# Pearson Correlation Matrix from Scratch
def correlation_matrix(X):
    \"\"\"
    Computes the Pearson correlation matrix for feature matrix X (N x D) using pure linear algebra.
    \"\"\"
    N = X.shape[0]
    X_centered = X - np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=1)
    Z = X_centered / stds
    corr = (Z.T @ Z) / (N - 1)
    return corr

test_matrix = rng.normal(size=(100, 3))
corr_scratch = correlation_matrix(test_matrix)
corr_numpy   = np.corrcoef(test_matrix, rowvar=False)

print("Correlation Matrix from Scratch:\\n", np.round(corr_scratch, 4))
print("Max discrepancy vs np.corrcoef  :", np.max(np.abs(corr_scratch - corr_numpy)))
"""))

    # 53. Covariance
    cells.append(('markdown', """## 53. Sample Covariance Matrix: `np.cov()` Mechanics

### 1. Explanation: The `rowvar` Trap
By default, `np.cov(m)` assumes that **rows represent variables and columns represent observations** (the reverse of standard Data Science conventions!).
To compute the covariance of an $N \\times D$ tabular feature matrix where rows are samples and columns are features, you **MUST pass `rowvar=False`**:
$$\\Sigma = \\text{np.cov}(X, \\text{rowvar=False})$$
"""))

    cells.append(('code', """# Covariance Matrix Demonstration and the rowvar Trap
X_samples = np.array([
    [1.0, 2.0, 3.0],
    [2.0, 4.0, 6.0],
    [3.0, 5.0, 8.0],
    [4.0, 7.0, 11.0]
]) # 4 observations x 3 features

cov_matrix = np.cov(X_samples, rowvar=False)
print(f"Feature Matrix Shape: {X_samples.shape} (4 samples x 3 features)")
print("Sample Covariance Matrix (3x3):\\n", np.round(cov_matrix, 3))
"""))

    # 54. Random Sampling for ML
    cells.append(('markdown', """## 54. Reproducible Random Sampling & Permutations

### 1. Explanation
In Machine Learning:
* `rng.permutation(N)`: Shuffles integers $0$ to $N-1$ without replacement (ideal for dataset splitting).
* `rng.choice(a, size=K, replace=True)`: Bootstrap resampling with replacement.
"""))

    cells.append(('code', """# Random Sampling for Machine Learning
N_TOTAL = 10
permuted_indices = rng.permutation(N_TOTAL)
print(f"Permuted Indices (N={N_TOTAL}):", permuted_indices)

# Bootstrap Sampling (With Replacement)
bootstrap_draw = rng.choice(permuted_indices, size=N_TOTAL, replace=True)
print("Bootstrap Resample (with replacement):", bootstrap_draw)
"""))

    # 55. NumPy Implementation of Train/Test Split
    cells.append(('markdown', """## 55. Pure NumPy Train/Test Dataset Partitioner

### 1. Explanation
Implementing `train_test_split` in pure NumPy without Scikit-learn:
1. Generate a random permutation of index integers.
2. Determine split boundary based on test ratio.
3. Slice $X$ and $y$ arrays using advanced integer indexing.
"""))

    cells.append(('code', """# Pure NumPy train_test_split Implementation
def train_test_split_numpy(X, y, test_size=0.2, random_state=42):
    \"\"\"
    Partitions feature matrix X and target y into training and testing sets.
    \"\"\"
    rng_local = np.random.default_rng(random_state)
    N = len(X)
    shuffled_indices = rng_local.permutation(N)

    split_boundary = int(N * (1.0 - test_size))
    train_idx = shuffled_indices[:split_boundary]
    test_idx = shuffled_indices[split_boundary:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]

# Test on synthetic dataset
X_mock = np.arange(20).reshape(10, 2)
y_mock = np.arange(10)

X_tr, X_te, y_tr, y_te = train_test_split_numpy(X_mock, y_mock, test_size=0.3, random_state=42)
print(f"Original: {len(X_mock)} -> Train: {len(X_tr)} (70%) | Test: {len(X_te)} (30%)")
print("Train Targets:", y_tr)
print("Test Targets :", y_te)
"""))

    # 56. Batching
    cells.append(('markdown', """## 56. High-Performance Mini-Batch Slicing

### 1. Explanation: Why Batching Loops are FAST
Iterating element-by-element (`for x in array:`) is slow due to interpreter dispatch.
In contrast, **mini-batch iteration** steps through arrays in large slices (`batch = X[start:end]`):
* Slicing creates a zero-copy view.
* Operations inside each batch are fully vectorized in C.
* Memory usage is strictly bounded to the batch size!
"""))

    cells.append(('code', """# Pure NumPy Mini-Batch Generator
def generate_batches(X, y, batch_size=32, shuffle=True, seed=42):
    \"\"\"
    Yields mini-batches of data as zero-copy views.
    \"\"\"
    N = len(X)
    indices = np.arange(N)
    if shuffle:
        rng_b = np.random.default_rng(seed)
        indices = rng_b.permutation(N)

    for start_idx in range(0, N, batch_size):
        end_idx = min(start_idx + batch_size, N)
        batch_idx = indices[start_idx:end_idx]
        yield X[batch_idx], y[batch_idx]

# Verification
X_large = rng.normal(size=(100, 4))
y_large = rng.integers(0, 2, size=100)

batch_count = 0
for b_X, b_y in generate_batches(X_large, y_large, batch_size=32, shuffle=False):
    batch_count += 1
    print(f"Batch #{batch_count}: X_batch shape = {b_X.shape}, y_batch shape = {b_y.shape}")
"""))

    # 57. NumPy + Machine Learning Pattern
    cells.append(('markdown', """## 57. End-to-End Linear Model Inference: $X_{\\text{scaled}} W + b$

### 1. Shape Trace Breakdown
Let us trace the tensor geometry at each stage of a multi-output linear model:
* Raw input: $X \\in \\mathbb{R}^{N \\times D}$
* Standardized: $X_{\\text{scaled}} \\in \\mathbb{R}^{N \\times D}$
* Weights: $W \\in \\mathbb{R}^{D \\times K}$
* Bias: $b \\in \\mathbb{R}^{K}$ (or $\\mathbb{R}^{1 \\times K}$)
* Prediction: $\\hat{Y} = X_{\\text{scaled}} @ W + b \\in \\mathbb{R}^{N \\times K}$
"""))

    cells.append(('code', """# Multi-Output Linear Model Forward Inference Pipeline
N_SAMPLES, D_FEATURES, K_OUTPUTS = 10, 4, 2

# 1. Ingest raw data
X_raw = rng.uniform(20.0, 80.0, size=(N_SAMPLES, D_FEATURES))
# 2. Standardize
X_scaled, _, _ = standardize_features(X_raw)

# 3. Model Parameters
W = rng.normal(0.0, 1.0, size=(D_FEATURES, K_OUTPUTS))
b = np.array([0.5, -1.2]) # Broadcasts across all N samples

# 4. Forward Prediction
Y_pred = X_scaled @ W + b

print(f"X_scaled Shape : {X_scaled.shape}")
print(f"Weight W Shape : {W.shape}")
print(f"Bias b Shape   : {b.shape}")
print(f"Y_pred Shape   : {Y_pred.shape} (N={N_SAMPLES} samples x K={K_OUTPUTS} targets)")
"""))

    # 58. Batch Linear Prediction
    cells.append(('markdown', """## 58. Large-Scale Batched Model Prediction

### 1. Explanation
When predicting across $10,000,000$ records, a single matrix product requires massive contiguous RAM.
Computing predictions in mini-batches keeps memory constant while yielding numerically identical results.
"""))

    cells.append(('code', """# Batched vs Full Matrix Prediction Verification
N_RECORDS = 5_000
X_prod = rng.normal(size=(N_RECORDS, 5))
w_prod = rng.normal(size=5)

# Full matrix prediction
y_full = X_prod @ w_prod

# Batched prediction (batch_size = 1000)
y_batched = np.empty(N_RECORDS)
for start in range(0, N_RECORDS, 1000):
    end = min(start + 1000, N_RECORDS)
    y_batched[start:end] = X_prod[start:end] @ w_prod

print("Max discrepancy between Full and Batched Predictions:", np.max(np.abs(y_full - y_batched)))
"""))

    # 59. NumPy + Image Arrays
    cells.append(('markdown', """## 59. Advanced Computer Vision Tensor Operations

### 1. Explanation
Images are $N$-dimensional tensors:
* Grayscale: $(H, W)$
* Color RGB: $(H, W, 3)$
* Batch of Images: $(B, H, W, 3)$

Essential Computer Vision transformations in pure NumPy:
* Channel swapping / extraction
* Spatial slicing (cropping)
* Coordinate flipping (`arr[::-1, :]` for vertical flip, `arr[:, ::-1]` for horizontal flip)
* Pixel brightness adjustment via clipping
"""))

    cells.append(('code', """# Advanced Image Array Manipulation
# Create a synthetic 64x64 RGB pattern
H, W = 64, 64
img = np.zeros((H, W, 3), dtype=np.uint8)

# Vertical gradient on Red channel
img[:, :, 0] = np.linspace(0, 255, H, dtype=np.uint8)[:, np.newaxis]
# Horizontal gradient on Green channel
img[:, :, 1] = np.linspace(0, 255, W, dtype=np.uint8)[np.newaxis, :]
# Central Blue Square
img[20:44, 20:44, 2] = 255

# 1. Horizontal Flip (Mirror Image)
img_flipped = img[:, ::-1, :]

# 2. Crop Central Region
img_cropped = img[16:48, 16:48, :]

# 3. Brightness Adjustment (+50 brightness with clipping)
img_bright = np.clip(img.astype(np.int16) + 50, 0, 255).astype(np.uint8)

# Visual Display
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
axes[0].imshow(img)
axes[0].set_title("Original RGB (64x64x3)", fontweight='bold')
axes[0].axis('off')

axes[1].imshow(img_flipped)
axes[1].set_title("Horizontal Flip ([:, ::-1])", fontweight='bold')
axes[1].axis('off')

axes[2].imshow(img_cropped)
axes[2].set_title("Cropped [16:48, 16:48]", fontweight='bold')
axes[2].axis('off')

axes[3].imshow(img_bright)
axes[3].set_title("Brightness +50 (Clipped)", fontweight='bold')
axes[3].axis('off')

plt.tight_layout()
plt.show()
"""))

    # 60. NumPy + Time Series
    cells.append(('markdown', """## 60. Numerical Time Series Preprocessing: Lags & Rolling Convolutions

### 1. Explanation: Engineering Autoregressive Features
In time series forecasting, we predict $y_t$ using lagged historical observations:
$$X_t = [y_{t-1}, y_{t-2}, y_{t-3}]$$
In pure NumPy, we construct lagged feature matrices using 1D slicing without loops!
"""))

    cells.append(('code', """# Autoregressive Lagged Matrix Construction
time_series = np.array([10.0, 12.0, 15.0, 14.0, 18.0, 21.0, 20.0, 25.0])
print("Original Time Series:", time_series)

# Construct 2-period lagged feature matrix:
# Row t: [y_{t-1}, y_{t-2}] -> Target: y_t
# Slices:
# Target y: indices 2 to end
# Lag 1:    indices 1 to -1
# Lag 2:    indices 0 to -2
y_target = time_series[2:]
lag_1    = time_series[1:-1]
lag_2    = time_series[:-2]

X_lagged = np.column_stack([lag_1, lag_2])

print("\\nAutoregressive Dataset (Lags 1 & 2 -> Target):")
print(" [Lag_1, Lag_2] -> Target")
for i in range(len(y_target)):
    print(f"  {X_lagged[i]} -> {y_target[i]:.1f}")
"""))

    return cells

if __name__ == "__main__":
    cells = get_cells()
    print(f"Part 05 loaded successfully with {len(cells)} cells.")
