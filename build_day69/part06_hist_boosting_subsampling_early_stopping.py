"""
part06_hist_boosting_subsampling_early_stopping.py
Sections 9, 10 & 11: Histogram-Based Boosting, Stochastic Subsampling, and Early Stopping
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 9: HISTOGRAM-BASED GRADIENT BOOSTING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 9 — Histogram-Based Gradient Boosting

### 9.1 Exact Split Search vs. Histogram Binning

In classical Gradient Boosted Decision Trees, finding the optimal split on a continuous feature with $n$ samples requires:
1. **Continuous Sorting ($O(n \log n)$)**: Every feature column is sorted in ascending order.
2. **Exhaustive Threshold Evaluation ($n-1$ splits)**: The algorithm scans all $n-1$ adjacent midpoints, computing impurity reduction at each threshold.
3. **Repeated Overhead**: This sorting and scanning is re-executed across all $p$ features at every internal node of every tree.

**Histogram-Based Gradient Boosting** (introduced by LightGBM and adopted by scikit-learn's `HistGradientBoosting`) replaces this exact search with **discrete histogram binning**:
1. **One-Time Pre-Discretization ($O(n)$)**: Continuous values are grouped into at most $K = 256$ integer bins (stored as compact 1-byte `uint8` integers).
2. **Histogram Construction ($O(n)$)**: Building gradient and Hessian histograms for 256 bins requires a single linear pass over the data.
3. **Constant-Time Split Search ($O(K)$)**: Evaluating candidate split thresholds takes constant time $O(256)$, completely independent of dataset size $n$!
4. **The Histogram Subtraction Trick**: Once the histogram for one child node is constructed, the sibling node's histogram is computed instantaneously via subtraction:
   $$H_{\text{sibling}} = H_{\text{parent}} - H_{\text{child}}$$
   cutting histogram construction latency by $50\%$ across all branching levels.

---

### 9.2 Demonstration: Continuous Feature Binning
"""))

    # Code Cell: Feature binning demonstration
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.preprocessing import KBinsDiscretizer

# Generate 30 continuous floating-point observations
rng = np.random.default_rng(42)
raw_continuous_feature = np.sort(rng.normal(50.0, 15.0, size=30))

# Discretize into 6 quantile bins
discretizer = KBinsDiscretizer(n_bins=6, encode="ordinal", strategy="quantile")
binned_feature = discretizer.fit_transform(raw_continuous_feature.reshape(-1, 1)).ravel()

# Display binning mapping
df_binning = pd.DataFrame({
    "Sample Index": np.arange(len(raw_continuous_feature)),
    "Exact Float Value": np.round(raw_continuous_feature, 3),
    "Assigned Integer Bin (0-5)": binned_feature.astype(int)
})

print("=" * 80)
print("CONTINUOUS VALUE TO DISCRETE HISTOGRAM BIN MAPPING (6 Bins)")
print("=" * 80)
display(df_binning.head(12))

print(f"\nExact unique continuous split thresholds to evaluate: {len(np.unique(raw_continuous_feature)) - 1}")
print(f"Discrete histogram bin thresholds to evaluate:       {len(discretizer.bin_edges_[0]) - 2}")
print(f"Candidate split reduction: {(1 - (len(discretizer.bin_edges_[0]) - 2) / (len(np.unique(raw_continuous_feature)) - 1)) * 100:.1f}%")
"""))

    # -------------------------------------------------------------------------
    # SECTION 10: ROW AND FEATURE SUBSAMPLING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 10 — Row and Feature Subsampling (Stochastic Boosting)

### 10.1 The Mechanics of Stochastic Regularization

In 2002, Jerome Friedman demonstrated that injecting controlled randomness into gradient boosting acts as a powerful regularizer, creating **Stochastic Gradient Boosting**:

1. **Row Subsampling (`subsample` $< 1.0$)**:
   - At each boosting iteration, a random fraction $f$ of training rows is sampled **without replacement**.
   - Tree split finding and optimal leaf weights are calculated exclusively on this subsample.
   - Decorrelates consecutive boosting trees and reduces per-iteration training time by $(1 - f)$.
2. **Column (Feature) Subsampling (`max_features` / `colsample_bytree`)**:
   - Only a random subset of features is evaluated at each tree (or each split).
   - Prevents dominant, highly predictive features from monopolizing root splits across all trees.
"""))

    # Code Cell: Subsampling benchmark
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# Generate non-linear benchmark dataset
rng = np.random.default_rng(42)
n_sub = 2000
X_sub = rng.uniform(-3, 3, size=(n_sub, 10))
y_sub = (
    2.2 * np.sin(X_sub[:, 0]) +
    1.5 * (X_sub[:, 1] ** 2) -
    1.8 * (X_sub[:, 0] * X_sub[:, 2]) +
    0.7 * X_sub[:, 3] +
    rng.normal(0, 1.0, size=n_sub)
)

X_tr_s, X_te_s, y_tr_s, y_te_s = train_test_split(X_sub, y_sub, test_size=0.20, random_state=42)

# Compare subsample fractions: 1.0 (deterministic), 0.8, 0.5, 0.2
subsample_fractions = [1.0, 0.8, 0.5, 0.2]
subsample_records = []

for frac in subsample_fractions:
    gbr_sub = GradientBoostingRegressor(
        n_estimators=120,
        learning_rate=0.08,
        max_depth=3,
        subsample=frac,
        random_state=42
    )
    gbr_sub.fit(X_tr_s, y_tr_s)
    
    tr_rmse = root_mean_squared_error(y_tr_s, gbr_sub.predict(X_tr_s))
    te_rmse = root_mean_squared_error(y_te_s, gbr_sub.predict(X_te_s))
    te_r2 = r2_score(y_te_s, gbr_sub.predict(X_te_s))
    
    subsample_records.append({
        "Row Subsample Fraction (f)": frac,
        "Train RMSE": round(tr_rmse, 4),
        "Test RMSE": round(te_rmse, 4),
        "Test R^2": round(te_r2, 4),
        "Generalization Gap": round(te_rmse - tr_rmse, 4)
    })

print("=" * 85)
print("STOCHASTIC SUBSAMPLING: BIAS-VARIANCE IMPACT")
print("=" * 85)
display(pd.DataFrame(subsample_records))
"""))

    # -------------------------------------------------------------------------
    # SECTION 11: EARLY STOPPING AND MODEL COMPLEXITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 11 — Early Stopping and Model Complexity

### 11.1 The Generalization Curve in Sequential Boosting

Because gradient boosting optimizes training empirical risk at every stage, training error is monotonically non-increasing. However, validation error follows a characteristic **U-shaped trajectory**:
1. **Underfitting Phase ($m < m^*$)**: Both training and validation errors decrease as the ensemble captures genuine non-linear signal.
2. **Optimal Model Complexity ($m^*$)**: Validation error reaches its global minimum.
3. **Overfitting Phase ($m > m^*$)**: Training error continues descending toward zero, but validation error climbs as subsequent trees memorize observation noise.

**Early Stopping** monitors validation loss after each iteration and halts training when validation error fails to improve by at least `tol` for `n_iter_no_change` consecutive iterations (**patience**).
"""))

    # Code Cell: Early stopping experiment and validation curves
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_squared_error

# Split training set into sub-training (80%) and validation (20%)
X_subtr_es, X_val_es, y_subtr_es, y_val_es = train_test_split(
    X_tr_s, y_tr_s, test_size=0.20, random_state=42
)

# Train GBR for 300 stages to trace full generalization curve
gbr_full = GradientBoostingRegressor(
    n_estimators=300,
    learning_rate=0.08,
    max_depth=4,
    random_state=42
)
gbr_full.fit(X_subtr_es, y_subtr_es)

# Extract stage-by-stage MSE trajectories
train_staged_mse = [mean_squared_error(y_subtr_es, p) for p in gbr_full.staged_predict(X_subtr_es)]
val_staged_mse = [mean_squared_error(y_val_es, p) for p in gbr_full.staged_predict(X_val_es)]

min_val_mse = min(val_staged_mse)
best_iteration = val_staged_mse.index(min_val_mse) + 1

# Figure: Training vs. Validation Loss Curve
fig, ax = plt.subplots(figsize=(10, 5))
stages = np.arange(1, 301)
ax.plot(stages, train_staged_mse, ":", label="Training MSE (Monotonic Descent)")
ax.plot(stages, val_staged_mse, linewidth=2, label="Validation MSE (U-Shaped Generalization)")
ax.axvline(best_iteration, color="red", linestyle="--", label=f"Optimal Early Stopping Checkpoint (m*={best_iteration})")
ax.scatter([best_iteration], [min_val_mse], color="red", s=50, zorder=5)

ax.set_title("Early Stopping Dynamics: Training Loss vs. Out-of-Sample Validation Loss")
ax.set_xlabel("Boosting Iteration (m)")
ax.set_ylabel("Mean Squared Error")
ax.grid(True)
ax.legend()
plt.tight_layout()
plt.show()

print(f"Optimal Early Stopping Checkpoint: Stage {best_iteration} (Min Val MSE = {min_val_mse:.4f})")
print(f"Overfitting Penalty at Stage 300:   +{val_staged_mse[-1] - min_val_mse:.4f} MSE degradation")
"""))

    # Native Early Stopping Demonstration
    cells.append(("markdown", r"""### 11.2 Scikit-Learn Native Early Stopping Deployment

Scikit-learn implements automated early stopping through:
- `validation_fraction=0.15`: Sequestering 15% of the training partition.
- `n_iter_no_change=15`: Patience window.
- `tol=1e-4`: Minimum required loss reduction.
"""))

    # Code Cell: Native early stopping execution
    cells.append(("code", r"""# Train with native automated early stopping
gbr_auto = GradientBoostingRegressor(
    n_estimators=500,           # High budget
    learning_rate=0.08,
    max_depth=4,
    validation_fraction=0.15,   # Sequester 15% for early stopping
    n_iter_no_change=15,        # Patience
    tol=1e-4,                   # Tolerance
    random_state=42
)
gbr_auto.fit(X_tr_s, y_tr_s)

actual_fitted_trees = gbr_auto.n_estimators_
test_rmse_auto = root_mean_squared_error(y_te_s, gbr_auto.predict(X_te_s))

print(f"Allocated Estimator Budget: 500 trees")
print(f"Actual Trees Fitted:        {actual_fitted_trees} trees")
print(f"Compute Savings:            {(1.0 - actual_fitted_trees / 500) * 100:.1f}%")
print(f"Untouched Test Set RMSE:    {test_rmse_auto:.4f}")
"""))

    return cells
