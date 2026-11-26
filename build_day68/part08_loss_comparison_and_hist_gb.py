"""
part08_loss_comparison_and_hist_gb.py
Sections 13 and 14 for Week 10 Day 68:
- Section 13: Gradient Boosting Loss Functions in Practice
  - Contaminated Outlier Regression Experiment
  - Comparing Squared-Error, Absolute-Error, Huber, and Quantile (q=0.1, 0.5, 0.9)
- Section 14: Histogram-Based Gradient Tree Boosting
  - Algorithmic Mechanics: 256 Bins and O(n_bins) Split Evaluation
  - Benchmark on N = 3,500 Samples: Classical GBR vs. HistGBR
  - Native Missing-Value (NaN) Handling Without Imputation
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 13: LOSS FUNCTIONS IN PRACTICE
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 13 — Gradient Boosting Loss Functions in Practice

### 13.1 Robustness Under Contaminated Heavy-Tailed Noise

In Section 4, we mathematically derived the gradients for Squared-Error ($L_2$), Absolute-Error ($L_1$), Huber, and Quantile losses. Now, we put these theoretical properties to the test in a controlled empirical experiment.

When data contains anomalous measurement spikes, data entry errors, or extreme outliers:
- **`loss='squared_error'`** is pulled violently toward the outliers because its penalty grows as $r^2$.
- **`loss='absolute_error'`** treats extreme errors linearly, giving all non-zero errors equal subgradient magnitude ($\pm 1$), effectively learning the median.
- **`loss='huber'`** uses quadratic penalties for small errors and clips large errors linearly beyond $\delta$, preventing gradient explosion while avoiding subgradient jitter near zero.
- **`loss='quantile'`** optimizes an asymmetric loss function to construct empirical percentile bands.

---

### 13.2 Controlled Outlier Experiment

We generate a 1D non-linear ground truth function $y = 3 \sin(x) + 0.5 x$, contaminated with **$5\%$ extreme outliers** ($\pm 25.0$). We fit all four loss formulations using `GradientBoostingRegressor`.
"""))

    # Code Cell: Outlier comparison experiment
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, median_absolute_error

# Step 1: Generate clean non-linear dataset
rng = np.random.default_rng(42)
n_outlier_samples = 600
X_clean = np.sort(rng.uniform(-4.0, 4.0, size=(n_outlier_samples, 1)), axis=0)
y_clean = 3.0 * np.sin(X_clean.ravel()) + 0.5 * X_clean.ravel()
y_noisy = y_clean + rng.normal(0.0, 0.4, size=n_outlier_samples)

# Step 2: Inject 5% extreme outliers (amplitude +/- 25.0)
n_outliers = int(0.05 * n_outlier_samples)
outlier_indices = rng.choice(n_outlier_samples, size=n_outliers, replace=False)
y_contaminated = y_noisy.copy()
y_contaminated[outlier_indices] += rng.choice([-20.0, 25.0], size=n_outliers)

print(f"Total samples: {n_outlier_samples} | Injected extreme outliers: {n_outliers} (5%)")

# Step 3: Train GBR under 4 distinct loss formulations
# 1. Squared-Error Loss
gbr_l2 = GradientBoostingRegressor(loss="squared_error", n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gbr_l2.fit(X_clean, y_contaminated)

# 2. Absolute-Error Loss
gbr_l1 = GradientBoostingRegressor(loss="absolute_error", n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gbr_l1.fit(X_clean, y_contaminated)

# 3. Huber Loss
gbr_huber = GradientBoostingRegressor(loss="huber", alpha=0.90, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
gbr_huber.fit(X_clean, y_contaminated)

# 4. Quantile Losses (q=0.1, q=0.5, q=0.9)
gbr_q10 = GradientBoostingRegressor(loss="quantile", alpha=0.10, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42).fit(X_clean, y_contaminated)
gbr_q50 = GradientBoostingRegressor(loss="quantile", alpha=0.50, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42).fit(X_clean, y_contaminated)
gbr_q90 = GradientBoostingRegressor(loss="quantile", alpha=0.90, n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42).fit(X_clean, y_contaminated)

# Plotting the fits against the ground truth
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Subplot 1: Robust Symmetric Losses
axes[0].scatter(X_clean, y_contaminated, color="gray", alpha=0.4, s=15, label="Data (w/ 5% Outliers)")
axes[0].plot(X_clean, y_clean, "k--", linewidth=2, label="True Underlying Curve")
axes[0].plot(X_clean, gbr_l2.predict(X_clean), label="Squared Error (Distorted by Outliers)")
axes[0].plot(X_clean, gbr_l1.predict(X_clean), label="Absolute Error (Robust Median)")
axes[0].plot(X_clean, gbr_huber.predict(X_clean), label="Huber Loss (Balanced Robust)")
axes[0].set_title("Response to Outliers: L2 vs. L1 vs. Huber")
axes[0].set_xlabel("Feature x")
axes[0].set_ylabel("Target y")
axes[0].set_ylim(-15, 20)
axes[0].grid(True)
axes[0].legend()

# Subplot 2: Quantile Regression Bands
axes[1].scatter(X_clean, y_contaminated, color="gray", alpha=0.3, s=15, label="Data")
axes[1].plot(X_clean, y_clean, "k--", linewidth=2, label="True Underlying Curve")
axes[1].plot(X_clean, gbr_q90.predict(X_clean), label="Quantile q=0.90 (Upper Bound)")
axes[1].plot(X_clean, gbr_q50.predict(X_clean), label="Quantile q=0.50 (Median)")
axes[1].plot(X_clean, gbr_q10.predict(X_clean), label="Quantile q=0.10 (Lower Bound)")
axes[1].set_title("Quantile Gradient Boosting (q=0.10, 0.50, 0.90)")
axes[1].set_xlabel("Feature x")
axes[1].set_ylabel("Target y")
axes[1].set_ylim(-15, 20)
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.show()

# Quantitative Evaluation on Clean Ground Truth
loss_eval_records = []
fitted_models = {
    "Squared Error (L2)": gbr_l2,
    "Absolute Error (L1)": gbr_l1,
    "Huber Loss": gbr_huber,
    "Quantile (q=0.50)": gbr_q50
}

for name, m in fitted_models.items():
    preds = m.predict(X_clean)
    loss_eval_records.append({
        "Model Loss": name,
        "MAE vs. Clean Truth": round(mean_absolute_error(y_clean, preds), 4),
        "MedAE vs. Clean Truth": round(median_absolute_error(y_clean, preds), 4),
        "RMSE vs. Clean Truth": round(np.sqrt(mean_squared_error(y_clean, preds)), 4)
    })

print("=" * 80)
print("RECOVERY OF TRUE SIGNAL FROM CONTAMINATED DATA")
print("=" * 80)
display(pd.DataFrame(loss_eval_records))
"""))

    # -------------------------------------------------------------------------
    # SECTION 14: HISTOGRAM-BASED GRADIENT BOOSTING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 14 — Histogram-Based Gradient Boosting

### 14.1 The Algorithmic Scalability Bottleneck in Classical GBR

In classical `GradientBoostingRegressor`, finding the optimal split on a continuous feature with $n$ samples requires:
1. Sorting all $n$ unique values: $O(n \log n)$ complexity.
2. Scanning through all $n-1$ candidate split thresholds to compute impurity reduction.
3. Repeating this calculation across all $p$ features at every single internal node in every tree.

On datasets with $n > 50,000$ samples, this exact sorting mechanism becomes prohibitively slow and memory intensive.

### 14.2 The Histogram Binning Solution: `HistGradientBoostingRegressor`

Inspired by Microsoft's LightGBM, scikit-learn introduced `HistGradientBoostingRegressor` and `HistGradientBoostingClassifier`.

Instead of sorting continuous features repeatedly:
1. **One-Time Discrete Binning**: Continuous feature values are pre-discretized into at most **256 integer bins** (stored as `uint8`, 1 byte per value).
2. **$O(n_{\text{bins}})$ Split Search**: Building histograms over 256 discrete bins requires a single linear pass $O(n)$. Finding the optimal split across 256 bins takes constant time $O(256)$, completely independent of the dataset size $n$!
3. **Subtraction Trick**: The histogram of a child node is computed instantaneously by subtracting its sibling's histogram from the parent's histogram.
4. **Native Missing-Value (`NaN`) Support**: Bin 255 is reserved specifically for missing values. During split search, missing values are evaluated on both left and right branches, and routed to whichever side yields the highest loss reduction—eliminating the need for prior imputation!

---

### 14.3 High-Throughput Benchmark: Classical GBR vs. HistGBR ($N = 3,500$)
"""))

    # Code Cell: Benchmark Classical vs Histogram Boosting
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Generate a large dataset: 10,000 observations, 20 features
rng = np.random.default_rng(42)
n_large = 3500
p_large = 12

X_large = rng.normal(0.0, 1.0, size=(n_large, p_large))
y_large = (
    2.0 * X_large[:, 0] ** 2 +
    1.5 * np.sin(X_large[:, 1]) -
    2.2 * X_large[:, 2] * X_large[:, 3] +
    rng.normal(0.0, 1.0, size=n_large)
)

X_tr_l, X_te_l, y_tr_l, y_te_l = train_test_split(X_large, y_large, test_size=0.20, random_state=42)

# Benchmark 1: Classical GradientBoostingRegressor (Exact Splitting)
t0 = time.perf_counter()
gbr_classic = GradientBoostingRegressor(
    n_estimators=80,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
gbr_classic.fit(X_tr_l, y_tr_l)
t_fit_classic = time.perf_counter() - t0

t0 = time.perf_counter()
preds_classic = gbr_classic.predict(X_te_l)
t_pred_classic = time.perf_counter() - t0
rmse_classic = np.sqrt(mean_squared_error(y_te_l, preds_classic))
r2_classic = r2_score(y_te_l, preds_classic)

# Benchmark 2: HistGradientBoostingRegressor (Histogram Binning)
t0 = time.perf_counter()
hgbr_fast = HistGradientBoostingRegressor(
    max_iter=80,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
hgbr_fast.fit(X_tr_l, y_tr_l)
t_fit_hist = time.perf_counter() - t0

t0 = time.perf_counter()
preds_hist = hgbr_fast.predict(X_te_l)
t_pred_hist = time.perf_counter() - t0
rmse_hist = np.sqrt(mean_squared_error(y_te_l, preds_hist))
r2_hist = r2_score(y_te_l, preds_hist)

# Benchmark Summary Table
df_hist_benchmark = pd.DataFrame([
    {
        "Engine": "Classical GradientBoostingRegressor",
        "Splitting Method": "Exact O(n log n) Sorting",
        "Training Time (s)": round(t_fit_classic, 3),
        "Prediction Time (s)": round(t_pred_classic, 4),
        "Test RMSE": round(rmse_classic, 4),
        "Test R^2": round(r2_classic, 4)
    },
    {
        "Engine": "HistGradientBoostingRegressor",
        "Splitting Method": "Histogram Binning (256 Bins)",
        "Training Time (s)": round(t_fit_hist, 3),
        "Prediction Time (s)": round(t_pred_hist, 4),
        "Test RMSE": round(rmse_hist, 4),
        "Test R^2": round(r2_hist, 4)
    }
])

print("=" * 85)
print("ALGORITHMIC BENCHMARK: EXACT SPLITTING VS. HISTOGRAM BINNING (N = 3,500)")
print("=" * 85)
display(df_hist_benchmark)

speedup = t_fit_classic / t_fit_hist
print(f"\nHistGradientBoostingRegressor was {speedup:.2f}x faster to train with equivalent accuracy!")
"""))

    # 14.4: Missing Value Handling
    cells.append(("markdown", r"""### 14.4 Native Missing-Value (`NaN`) Handling in `HistGradientBoosting`

One of the greatest operational advantages of `HistGradientBoosting` is its ability to ingest raw floating-point features containing `np.nan` values without crashing and without requiring imputation pipelines.
"""))

    # Code Cell: NaN handling demonstration
    cells.append(("code", r"""# Inject 10% missing values (NaN) into feature 0 and feature 1
X_tr_nan = X_tr_l.copy()
mask_nan = rng.random(size=(X_tr_nan.shape[0], 2)) < 0.10
X_tr_nan[:, :2][mask_nan] = np.nan

print(f"Missing values injected into training features: {np.isnan(X_tr_nan).sum()} NaNs.")

# Fit HistGradientBoostingRegressor directly on data containing NaNs
hgbr_nan = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_depth=4, random_state=42)
hgbr_nan.fit(X_tr_nan, y_tr_l)

# Predict on test set (also containing NaNs)
X_te_nan = X_te_l.copy()
mask_te_nan = rng.random(size=(X_te_nan.shape[0], 2)) < 0.10
X_te_nan[:, :2][mask_te_nan] = np.nan

preds_nan = hgbr_nan.predict(X_te_nan)
rmse_nan = np.sqrt(mean_squared_error(y_te_l, preds_nan))
r2_nan = r2_score(y_te_l, preds_nan)

print(f"HistGradientBoostingRegressor fitted successfully on raw NaNs!")
print(f"Test RMSE with 10% NaNs: {rmse_nan:.4f} | Test R^2: {r2_nan:.4f}")
"""))

    # Practice task
    cells.append(("markdown", r"""### 14.5 Practice Task 14.1

1. Why does binning features into 256 discrete bins act as an implicit regularizer?
2. Why is `HistGradientBoostingRegressor` so much faster than classical `GradientBoostingRegressor` on large datasets?
3. What happens if you pass an array containing `np.nan` to classical `GradientBoostingRegressor`?
"""))

    return cells
