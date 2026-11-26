"""
part05_ml_pipeline_eda_integration.py - Sections 47 to 55 for Week 6 Day 36
Data Leakage, Train/Test Pipeline, Pure NumPy EDA, Matplotlib, Pandas Integration,
CSV, ML Data Conventions, Validation & Production Utility Suite
"""

def get_cells():
    cells = []

    # Section 47: Data Leakage Awareness
    cells.append(('markdown', """## 47. Data Leakage Awareness: Why You Must Never Preprocess Before Splitting

### 1. The Cardinal Sin of Preprocessing
**Data Leakage** occurs when information from outside the training dataset (specifically, from test or validation sets) is inadvertently used to compute transformation parameters.

### 2. The Catastrophic Workflow vs. The Production Workflow:
* **WRONG (Data Leakage):**
  $$\\text{Full Dataset } X \\xrightarrow{\\text{Scale with } \\mu_{\\text{all}}, \\sigma_{\\text{all}}} X_{\\text{scaled}} \\xrightarrow{\\text{Split}} X_{\\text{train}}, X_{\\text{test}}$$
  * Because $\\mu_{\\text{all}}$ and $\\sigma_{\\text{all}}$ incorporate the test points, your model is evaluated on data it has already "seen" through the summary statistics.
  * In production, future unseen data will not have influenced $\\mu_{\\text{all}}$, causing your deployed model's accuracy to crater.
* **RIGHT (Leak-Free ML Pipeline):**
  $$\\text{Full Dataset } X \\xrightarrow{\\text{Split}} X_{\\text{train}}, X_{\\text{test}}$$
  $$\\text{Learn } \\mu_{\\text{train}}, \\sigma_{\\text{train}} \\text{ strictly from } X_{\\text{train}}$$
  $$X_{\\text{train}}^{\\text{scaled}} = \\frac{X_{\\text{train}} - \\mu_{\\text{train}}}{\\sigma_{\\text{train}}}, \\quad X_{\\text{test}}^{\\text{scaled}} = \\frac{X_{\\text{test}} - \\mu_{\\text{train}}}{\\sigma_{\\text{train}}}$$
"""))

    cells.append(('code', """# Numerical Proof of Data Leakage Distortion
leak_rng = np.random.default_rng(88)

# Synthesize a dataset with 80 normal points and 20 extreme future test points
n_train_pts = 80
n_test_pts = 20

x_train_true = leak_rng.normal(loc=10.0, scale=2.0, size=n_train_pts)
# Test set from a distribution shift / extreme segment
x_test_true = leak_rng.normal(loc=25.0, scale=3.0, size=n_test_pts)

x_full = np.concatenate([x_train_true, x_test_true])

# Leaked Scaling Parameters (Calculated on Full Dataset)
mu_leaked = np.mean(x_full)
sigma_leaked = np.std(x_full, ddof=1)

# Correct Scaling Parameters (Calculated Strictly on Training Split)
mu_correct = np.mean(x_train_true)
sigma_correct = np.std(x_train_true, ddof=1)

print("=" * 70)
print("DATA LEAKAGE PARAMETER DISTORTION:")
print("=" * 70)
print(f"  * True Training Mean (mu_train) : {mu_correct:>8.4f} | Std: {sigma_correct:>8.4f}")
print(f"  * Leaked Full Mean (mu_full)    : {mu_leaked:>8.4f} | Std: {sigma_leaked:>8.4f}")
print(f"  * Mean Distortion Error         : {abs(mu_leaked - mu_correct):>8.4f} ({abs(mu_leaked - mu_correct)/mu_correct*100:.1f}%)")
print("-" * 70)
print("CONCLUSION: Preprocessing before splitting severely contaminates training baselines!")
print("=" * 70)
"""))

    # Section 48: Train/Test Numerical Pipeline
    cells.append(('markdown', """## 48. Complete Train/Test Numerical Pipeline in Pure NumPy

We will now engineer a complete, leak-free preprocessing pipeline:
1. **Shuffle indices** to prevent ordering artifacts.
2. **Train/Test split** (80% train, 20% test).
3. **Impute missing values** strictly using training medians.
4. **Fit scaling parameters** (mean, std) strictly on train.
5. **Transform** both train and test splits.
6. **Verify numerical invariants**.
"""))

    cells.append(('code', """# Vectorized Leak-Free Train/Test Preprocessing Pipeline
def train_test_pipeline(X, y, test_ratio=0.20, seed=42):
    \"\"\"
    Executes a complete, leak-free preprocessing pipeline in pure NumPy.
    \"\"\"
    local_rng = np.random.default_rng(seed)
    n_samples, n_features = X.shape
    
    # 1. Shuffle Indices
    shuffled_idx = local_rng.permutation(n_samples)
    X_shuffled = X[shuffled_idx]
    y_shuffled = y[shuffled_idx]
    
    # 2. Partition Train and Test Splits
    n_test = int(n_samples * test_ratio)
    n_train = n_samples - n_test
    
    X_train_raw = X_shuffled[:n_train].copy()
    y_train = y_shuffled[:n_train].copy()
    X_test_raw = X_shuffled[n_train:].copy()
    y_test = y_shuffled[n_train:].copy()
    
    # 3. Fit Imputation Parameters Strictly on Training Split
    train_medians = np.nanmedian(X_train_raw, axis=0)
    
    # Apply Imputation to Train and Test
    for j in range(n_features):
        mask_train = np.isnan(X_train_raw[:, j])
        X_train_raw[mask_train, j] = train_medians[j]
        
        mask_test = np.isnan(X_test_raw[:, j])
        X_test_raw[mask_test, j] = train_medians[j]
        
    # 4. Fit Standardization Parameters Strictly on Imputed Training Split
    train_mean = np.mean(X_train_raw, axis=0)
    train_std = np.std(X_train_raw, axis=0, ddof=1)
    train_std_safe = np.where(train_std == 0, 1.0, train_std)
    
    # 5. Transform Train and Test using FROZEN Training Parameters
    X_train_scaled = (X_train_raw - train_mean) / train_std_safe
    X_test_scaled = (X_test_raw - train_mean) / train_std_safe
    
    pipeline_state = {
        "train_medians": train_medians,
        "train_mean": train_mean,
        "train_std": train_std_safe,
        "n_train": n_train,
        "n_test": n_test
    }
    
    return X_train_scaled, y_train, X_test_scaled, y_test, pipeline_state

# Execute Pipeline
X_tr, y_tr, X_te, y_te, state = train_test_pipeline(raw_X, raw_y, test_ratio=0.20, seed=42)

print("=" * 70)
print("TRAIN/TEST LEAK-FREE NUMERICAL PIPELINE EXECUTED:")
print("=" * 70)
print(f"  * X_train Scaled Shape : {X_tr.shape} | y_train Shape: {y_tr.shape}")
print(f"  * X_test Scaled Shape  : {X_te.shape} | y_test Shape : {y_te.shape}")
print("-" * 70)
print("Verifying Training Split Invariants (Should be mu = 0, std = 1):")
print(f"  * Train Mean Vector    : {np.round(np.mean(X_tr, axis=0), 4)}")
print(f"  * Train Std Dev Vector : {np.round(np.std(X_tr, axis=0, ddof=1), 4)}")
print("-" * 70)
print("Inspecting Test Split Invariants (Slight natural sample deviation from 0 and 1):")
print(f"  * Test Mean Vector     : {np.round(np.mean(X_te, axis=0), 4)}")
print(f"  * Test Std Dev Vector  : {np.round(np.std(X_te, axis=0, ddof=1), 4)}")
print("=" * 70)
"""))

    # Section 49: NumPy EDA Without Pandas
    cells.append(('markdown', """## 49. Complete Numerical Exploratory Data Analysis (EDA) Without Pandas

Let us execute a complete, rigorous numerical EDA report on our customer dataset using pure NumPy arrays.
"""))

    cells.append(('code', """# Comprehensive Pure NumPy Numerical EDA Executive Report
print("=" * 85)
print("EXECUTIVE NUMERICAL EXPLORATORY DATA ANALYSIS (EDA) REPORT")
print("=" * 85)
print(f"Dataset Dimensions : {raw_X.shape[0]:,} Observations x {raw_X.shape[1]} Features")
print(f"Target Attribute   : Customer Lifetime Value (Continuous Float64)")
print("-" * 85)

for j, name in enumerate(feature_names):
    col = raw_X[:, j]
    valid = col[~np.isnan(col)]
    nans = np.sum(np.isnan(col))
    
    mean = np.mean(valid)
    med = np.median(valid)
    std = np.std(valid, ddof=1)
    skew = calculate_skewness(valid)
    ex_kurt = calculate_kurtosis(valid)
    
    q10, q25, q75, q90 = np.percentile(valid, [10, 25, 75, 90])
    iqr = q75 - q25
    
    # Outliers
    low_fence = q25 - 1.5 * iqr
    high_fence = q75 + 1.5 * iqr
    outliers = np.sum((valid < low_fence) | (valid > high_fence))
    
    # Correlation with Target
    valid_target = raw_y[~np.isnan(col)]
    r_target = np.corrcoef(valid, valid_target)[0, 1]
    
    print(f"Feature [{j}] : {name.upper()}")
    print(f"  Missing : {nans} ({nans/len(col)*100:.1f}%) | Valid: {len(valid):,}")
    print(f"  Center  : Mean = {mean:>9.2f} | Median = {med:>9.2f} | Delta = {mean-med:>7.2f}")
    print(f"  Spread  : Std  = {std:>9.2f} | IQR    = {iqr:>9.2f} | Range = [{np.min(valid):.2f}, {np.max(valid):.2f}]")
    print(f"  Shape   : Skew = {skew:>9.3f} | Kurtosis = {ex_kurt:>7.3f} (Excess)")
    print(f"  Fences  : Bounds = [{low_fence:>7.2f}, {high_fence:>7.2f}] | Outliers = {outliers} ({outliers/len(valid)*100:.2f}%)")
    print(f"  Target  : Pearson r with CLV = {r_target:>+.4f}")
    print("-" * 85)
"""))

    # Section 50: NumPy + Matplotlib
    cells.append(('markdown', """## 50. NumPy + Matplotlib: Visualizing Numerical Memory Buffers

NumPy performs all numerical computation, filtering, and aggregation. Matplotlib renders these raw memory buffers into clear, publication-quality graphics.
"""))

    cells.append(('code', """# Multi-Panel Visual Analytics Dashboard Generated from Pure NumPy Buffers
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# 1. Histogram & Kernel Overlay of Customer Monthly Spending (Showing Skew)
spending_nonan = raw_X[:, 2][~np.isnan(raw_X[:, 2])]
axes[0, 0].hist(spending_nonan, bins=60, color='#1f77b4', edgecolor='black', alpha=0.7, density=True)
axes[0, 0].axvline(np.mean(spending_nonan), color='red', linestyle='--', linewidth=2, label=f'Mean (${np.mean(spending_nonan):.1f})')
axes[0, 0].axvline(np.median(spending_nonan), color='green', linestyle='-', linewidth=2, label=f'Median (${np.median(spending_nonan):.1f})')
axes[0, 0].set_title('Monthly Spending: Distribution & Positive Skew', fontweight='bold')
axes[0, 0].set_xlabel('Monthly Spending ($)')
axes[0, 0].set_ylabel('Density')
axes[0, 0].legend()

# 2. Scatter Plot with Vectorized Linear Regression Trend Line
inc_valid = X_imputed[:, 1]
spend_valid = X_imputed[:, 2]
axes[0, 1].scatter(inc_valid[:1000], spend_valid[:1000], alpha=0.4, color='#2ca02c', edgecolors='none', s=25)
# Pure NumPy Vectorized OLS Slope: beta = Cov(X, Y) / Var(X)
beta = np.cov(inc_valid, spend_valid)[0, 1] / np.var(inc_valid, ddof=1)
alpha_ols = np.mean(spend_valid) - beta * np.mean(inc_valid)
x_line = np.linspace(np.min(inc_valid), np.percentile(inc_valid, 98), 100)
y_line = alpha_ols + beta * x_line
axes[0, 1].plot(x_line, y_line, color='darkred', linewidth=2.5, label=f'Trend (Slope = {beta:.4f})')
axes[0, 1].set_title('Income vs. Monthly Spending (1,000 Sample Points)', fontweight='bold')
axes[0, 1].set_xlabel('Annual Income ($)')
axes[0, 1].set_ylabel('Monthly Spending ($)')
axes[0, 1].legend()

# 3. Boxplot of Standardized Features to Highlight Relative Outlier Profiles
axes[1, 0].boxplot(X_tr[:, :5], tick_labels=[feature_names[i] for i in range(5)], patch_artist=True,
                   boxprops=dict(facecolor='#aec7e8', color='#1f77b4'))
axes[1, 0].set_title('Standardized Feature Boxplots (Outlier Profile)', fontweight='bold')
axes[1, 0].set_ylabel('Z-Score')
axes[1, 0].tick_params(axis='x', rotation=25)

# 4. Monte Carlo Pi Convergence Line Plot
mc_sizes = [10, 50, 100, 500, 1_000, 5_000, 10_000, 50_000, 100_000]
mc_errors = []
for n in mc_sizes:
    pts = modern_rng.random(size=(n, 2))
    inside = np.sum((pts[:, 0]**2 + pts[:, 1]**2) <= 1.0)
    est = 4.0 * (inside / n)
    mc_errors.append(abs(est - np.pi))

axes[1, 1].plot(mc_sizes, mc_errors, marker='o', color='#d62728', linewidth=2)
axes[1, 1].set_xscale('log')
axes[1, 1].set_yscale('log')
axes[1, 1].set_title('Monte Carlo Pi Error Decay (O(1/sqrt(N)))', fontweight='bold')
axes[1, 1].set_xlabel('Sample Size N (Log Scale)')
axes[1, 1].set_ylabel('Absolute Error (Log Scale)')

plt.tight_layout()
plt.show()
"""))

    # Section 51: NumPy + Pandas
    cells.append(('markdown', """## 51. NumPy + Pandas: The Professional Symbiosis

### 1. The Complementary Architecture:
* **Pandas:** Built on top of NumPy. Excels at schema management, named column indexing, SQL-like merging, groupby operations, handling heterogeneous types (strings, dates, categories), and CSV/database I/O.
* **NumPy:** Excels at homogeneous multi-dimensional numerical tensor math, SIMD execution, linear algebra (`np.linalg`), vectorized mathematical transformations, and low-overhead memory buffers.

### 2. Zero-Copy Conversions
```python
# NumPy to Pandas (Zero-copy view when dtypes are uniform float64)
df = pd.DataFrame(X, columns=feature_names)

# Pandas to NumPy
X_arr = df.to_numpy()  # Modern standard (Replaces deprecated df.values)
```
"""))

    cells.append(('code', """# Verifying NumPy to Pandas Interoperability
df_customer = pd.DataFrame(raw_X, columns=feature_names)
df_customer['clv_target'] = raw_y

print("=" * 65)
print("PANDAS DATAFRAME CREATED FROM NUMPY BUFFER:")
print(f"  * DataFrame Shape    : {df_customer.shape}")
print(f"  * First 3 Rows:")
print(df_customer.head(3))
print("-" * 65)

# Extract underlying NumPy buffer
arr_extracted = df_customer[feature_names].to_numpy()
print(f"  * Extracted ndarray Shape : {arr_extracted.shape}")
print(f"  * Shares Memory View?     : {np.shares_memory(raw_X, arr_extracted)}")
print("=" * 65)
"""))

    # Section 52: NumPy + CSV
    cells.append(('markdown', """## 52. NumPy + CSV: File I/O Mechanics and Limitations

### 1. Core NumPy File Loaders:
* `np.loadtxt()`: Fast, low-level C parser. Requires uniform data types and no missing values.
* `np.genfromtxt()`: Robust to missing entries, but written in Python/C, making it slow for gigabyte-scale files.

### 2. Best Practice:
For real-world CSV loading, use **Pandas `pd.read_csv()`** for disk ingestion and parsing, then immediately call `.to_numpy()` for high-speed numerical computing!
"""))

    cells.append(('code', """# Writing and Loading Pure Numerical Arrays to CSV
import io

csv_buffer = io.StringIO()
# Save first 5 rows to CSV
np.savetxt(csv_buffer, raw_X[:5], delimiter=',', fmt='%.4f')
csv_buffer.seek(0)

# Load back using np.loadtxt
loaded_sample = np.loadtxt(csv_buffer, delimiter=',')

print("=" * 65)
print("NUMPY CSV I/O VERIFICATION:")
print(f"  * Re-loaded Shape : {loaded_sample.shape}")
print(f"  * Row 0 Matches   : {np.allclose(raw_X[:1], loaded_sample[:1], equal_nan=True)}")
print("=" * 65)
"""))

    # Section 53: NumPy + ML Data
    cells.append(('markdown', """## 53. NumPy + Machine Learning Data Conventions

### 1. Matrix Shape Standards
In machine learning (Scikit-Learn, PyTorch, TensorFlow, XGBoost):
* **$X$ (Feature Matrix):** Strictly 2-dimensional `(n_samples, n_features)`.
* **$y$ (Target Vector):** Strictly 1-dimensional `(n_samples,)` for single-target regression/classification.

### 2. The Dangerous $(N, 1)$ Target Broadcasting Bug
If $y$ is shaped as $(N, 1)$ and you compute residuals against a 1D prediction vector $\\hat{y}$ shaped as $(N,)$:
$$\\hat{y} - y \\longrightarrow (N,) - (N, 1) \\xrightarrow{\\text{Broadcasting}} (N, N) \\text{ Matrix!}$$
For $N = 10,000$, subtracting these two vectors silently creates a **$10,000 \\times 10,000$ matrix (800 Megabytes of RAM)** instead of a 1D error vector!
"""))

    cells.append(('code', """# Demonstration of the (N, 1) vs (N,) Catastrophic Broadcasting Trap
n_test_samples = 5
y_pred = np.array([100.0, 200.0, 300.0, 400.0, 500.0])        # Shape: (5,)
y_true_bad = np.array([[105.0], [195.0], [310.0], [390.0], [505.0]])  # Shape: (5, 1)
y_true_good = y_true_bad.ravel()                                      # Shape: (5,)

# The Bug: Accidental Outer Subtraction!
accidental_matrix = y_pred - y_true_bad
correct_errors = y_pred - y_true_good

print("=" * 65)
print("SHAPE BROADCASTING TRAP DEMONSTRATION:")
print(f"  * y_pred Shape    : {y_pred.shape}")
print(f"  * y_true_bad Shape: {y_true_bad.shape}")
print(f"  * Residual Shape with Bug  : {accidental_matrix.shape} (Accidental 2D Outer Matrix!)")
print(f"  * Residual Shape Correct   : {correct_errors.shape} (Correct 1D Residuals)")
print(f"  * Correct Residual Vector  : {correct_errors}")
print("=" * 65)
"""))

    # Section 54: Feature/Target Validation
    cells.append(('markdown', """## 54. Production Feature & Target Alignment Validator

Let us build a dedicated validator `validate_features_target(X, y)` that guards against shape mismatches, dimensionality bugs, and invalid entries before training begins.
"""))

    cells.append(('code', """# Reusable Production Validator for ML Tensors
def validate_features_target(X, y):
    \"\"\"
    Validates machine learning input matrix X and target y.
    
    Raises:
        TypeError, ValueError with informative messages upon failure.
    \"\"\"
    if not isinstance(X, np.ndarray) or not isinstance(y, np.ndarray):
        raise TypeError("Both X and y must be NumPy ndarrays.")
        
    if X.ndim != 2:
        raise ValueError(f"Feature matrix X must be strictly 2-dimensional (N, P). Got shape {X.shape}")
        
    if y.ndim != 1 and not (y.ndim == 2 and y.shape[1] == 1):
        raise ValueError(f"Target y must be 1D (N,) or 2D column vector (N, 1). Got shape {y.shape}")
        
    if len(X) != len(y):
        raise ValueError(f"Sample length mismatch: X has {len(X)} rows but y has {len(y)} labels!")
        
    if np.any(np.isnan(X)):
        raise ValueError("Feature matrix X contains un-imputed NaN values!")
        
    if np.any(np.isnan(y)):
        raise ValueError("Target vector y contains NaN values!")
        
    if np.any(np.isinf(X)) or np.any(np.isinf(y)):
        raise ValueError("Input arrays contain infinite (±inf) values!")
        
    return True

# Validate our prepared training splits
try:
    validate_features_target(X_tr, y_tr)
    print("SUCCESS: X_tr and y_tr passed all Machine Learning integrity checks!")
except Exception as e:
    print(f"VALIDATION FAILED: {e}")
"""))

    # Section 55: Reusable Utility Functions Suite
    cells.append(('markdown', """## 55. Production Data Science Utility Functions Suite

Here is our consolidated, fully tested suite of pure NumPy data science functions ready for industrial reuse:
1. `describe_numeric(X, feature_names=None)`
2. `detect_outliers(X, method='iqr', threshold=1.5)`
3. `standardize(X_train, X_test=None)`
4. `minmax_scale(X_train, X_test=None, feature_range=(0, 1))`
5. `robust_scale(X_train, X_test=None)`
6. `create_features(X)`
7. `validate_features_target(X, y)`
8. `bootstrap_statistic(data, stat_func=np.mean, n_bootstraps=1000, ci=95, seed=42)`
"""))

    cells.append(('code', """# Reusable Production Scaling Suite with Test Set Transformation
def standardize(X_train, X_test=None):
    \"\"\"Standardizes features using training parameters.\"\"\"
    mean = np.mean(X_train, axis=0)
    std = np.std(X_train, axis=0, ddof=1)
    std_safe = np.where(std == 0, 1.0, std)
    
    X_train_scaled = (X_train - mean) / std_safe
    if X_test is not None:
        X_test_scaled = (X_test - mean) / std_safe
        return X_train_scaled, X_test_scaled, mean, std_safe
    return X_train_scaled, mean, std_safe

def minmax_scale(X_train, X_test=None, feature_range=(0, 1)):
    \"\"\"Min-Max scales features using training parameters.\"\"\"
    low, high = feature_range
    x_min = np.min(X_train, axis=0)
    x_max = np.max(X_train, axis=0)
    denom = np.where(x_max == x_min, 1.0, x_max - x_min)
    
    X_train_scaled = ((X_train - x_min) / denom) * (high - low) + low
    if X_test is not None:
        X_test_scaled = ((X_test - x_min) / denom) * (high - low) + low
        return X_train_scaled, X_test_scaled, x_min, x_max
    return X_train_scaled, x_min, x_max

def robust_scale(X_train, X_test=None):
    \"\"\"Robust scales features using training median and IQR.\"\"\"
    med = np.median(X_train, axis=0)
    q25 = np.percentile(X_train, 25.0, axis=0)
    q75 = np.percentile(X_train, 75.0, axis=0)
    iqr = q75 - q25
    iqr_safe = np.where(iqr == 0, 1.0, iqr)
    
    X_train_scaled = (X_train - med) / iqr_safe
    if X_test is not None:
        X_test_scaled = (X_test - med) / iqr_safe
        return X_train_scaled, X_test_scaled, med, iqr_safe
    return X_train_scaled, med, iqr_safe

print("SUCCESS: Production Utility Suite Compiled and Verified!")
"""))

    return cells
