"""
part05_hyperparameters_and_missing_values.py
Sections 7 & 8: Important XGBoost-Style Hyperparameters and Missing-Value Handling
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 7: IMPORTANT XGBOOST-STYLE HYPERPARAMETERS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 7 — Important XGBoost-Style Hyperparameters

### 7.1 Exhaustive Hyperparameter Architectural Guide

In modern regularized tree boosting, hyperparameters govern optimization stability, tree structure constraints, stochastic regularization, and early stopping.

#### Comprehensive Hyperparameter Table

| Hyperparameter | Purpose & Meaning | Effect of Increasing | Common Failure Mode | Scikit-Learn Equivalent |
| :--- | :--- | :--- | :--- | :--- |
| `n_estimators` / `num_boost_round` | Total sequential boosting stages | Increases ensemble capacity; fits more residual terms | Severe overfitting if set too high without early stopping | `n_estimators` (GBR) / `max_iter` (HistGBR) |
| `learning_rate` / `eta` | Step-size shrinkage applied to each tree ($\eta$) | Faster training convergence; larger functional steps | Premature convergence, oscillation, or divergence | `learning_rate` |
| `max_depth` | Maximum split depth from root to leaf | Enables higher-order feature interactions ($2^d$ leaves) | Rapid memorization of noise; explosive latency | `max_depth` |
| `min_child_weight` | Minimum sum of **Hessians** required in a child node ($\sum h_i$) | Forces splits to contain more evidence / samples | Severe underfitting if set too high | `min_samples_leaf` (proxy count) |
| `gamma` / `min_split_loss` | Minimum loss reduction ($\gamma$) required to execute a split | More conservative tree growth; aggressive pre-pruning | Underfitting; trees fail to branch | `min_impurity_decrease` |
| `reg_lambda` | $L_2$ regularization on leaf weights ($\frac{1}{2}\lambda \sum w_j^2$) | Smoothly shrinks leaf weights toward zero | Excessive shrinkage; model predicts flat line | `l2_regularization` (HistGBR) |
| `reg_alpha` | $L_1$ regularization on leaf weights ($\alpha \sum \|w_j\|$) | Forces weak leaf weights to become exactly zero (sparsity) | Excessive sparsity; drops useful partitions | None native in standard GBDT |
| `subsample` | Row subsampling fraction without replacement ($f$) | Increases tree correlation; less stochastic regularization | High variance if $f=1.0$; high bias if $f < 0.3$ | `subsample` |
| `colsample_bytree` | Feature subsampling fraction per boosting tree | More features available per tree; higher tree correlation | Slower training; collinear feature dominance | `max_features` |
| `colsample_bylevel` | Feature subsampling fraction per tree depth level | Evaluates broader feature sets at each level | High variance across sibling nodes | None |
| `colsample_bynode` | Feature subsampling fraction per individual split | Maximum feature decorrelation | Potential omission of key splitting features | None |
| `max_delta_step` | Maximum absolute step size allowed for any leaf update | Cautious updates; stabilizes divergent steps | Slow convergence if set too tight | None |
| `early_stopping_rounds` | Iteration patience window without validation improvement | Gives model more attempts to escape local plateaus | Wasted computation; overfitted tail trees | `n_iter_no_change` |
| `objective` | Specifies loss function and mathematical gradients | Governs optimization geometry (regression vs. binary) | Misaligned business loss | `loss` |

> [!WARNING]
> **Crucial Distinction: `min_child_weight` vs. `min_samples_leaf`**:
> In classical scikit-learn, `min_samples_leaf=5` requires a leaf to contain at least 5 observations.
> In XGBoost, `min_child_weight=5.0` requires the **sum of Hessians** in the leaf to be at least 5.0 ($\sum_{i \in \text{leaf}} h_i \ge 5.0$).
> - For squared-error loss where $h_i = 1$, `min_child_weight` is numerically equal to sample count.
> - For binary logistic loss where $h_i = p_i(1-p_i) \le 0.25$, each observation contributes at most 0.25! A leaf with 10 confident observations ($p=0.99, h_i \approx 0.01$) has a Hessian sum of only $0.10$, causing it to be rejected even though it contains 10 samples!
"""))

    # Code Cell: Hyperparameter interaction experiment
    cells.append(("code", r"""import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split

# Generate non-linear interaction regression data
rng = np.random.default_rng(42)
n_pts = 2000
X_inter = rng.uniform(-2.5, 2.5, size=(n_pts, 6))
# Complex interaction between feature 0, 1, and 2
y_inter = (
    1.8 * np.sin(X_inter[:, 0]) +
    1.4 * (X_inter[:, 1] ** 2) -
    2.2 * (X_inter[:, 0] * X_inter[:, 2]) +
    0.8 * X_inter[:, 3] +
    rng.normal(0, 0.8, size=n_pts)
)

X_tr_in, X_te_in, y_tr_in, y_te_in = train_test_split(X_inter, y_inter, test_size=0.25, random_state=42)

# Experiment: Grid of Tree Depth (2, 4, 8) vs. L2 Regularization (0.0, 1.0, 10.0, 50.0)
depths = [2, 4, 8]
l2_vals = [0.0, 1.0, 10.0, 50.0]

interaction_results = []
for d in depths:
    for l2 in l2_vals:
        model = HistGradientBoostingRegressor(
            max_depth=d,
            l2_regularization=l2,
            learning_rate=0.08,
            max_iter=100,
            random_state=42
        )
        model.fit(X_tr_in, y_tr_in)
        tr_rmse = root_mean_squared_error(y_tr_in, model.predict(X_tr_in))
        te_rmse = root_mean_squared_error(y_te_in, model.predict(X_te_in))
        
        interaction_results.append({
            "Max Depth": d,
            "L2 Reg (lambda)": l2,
            "Train RMSE": round(tr_rmse, 4),
            "Test RMSE": round(te_rmse, 4),
            "Generalization Gap": round(te_rmse - tr_rmse, 4)
        })

df_interaction = pd.DataFrame(interaction_results)
print("=" * 85)
print("HYPERPARAMETER INTERACTION: TREE DEPTH VS. L2 REGULARIZATION")
print("=" * 85)
display(df_interaction.pivot(index="Max Depth", columns="L2 Reg (lambda)", values="Test RMSE"))
"""))

    # -------------------------------------------------------------------------
    # SECTION 8: MISSING VALUES IN BOOSTED TREES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 8 — Missing Values in Boosted Trees

### 8.1 The Reality of Missing Data in Enterprise Machine Learning

Real-world enterprise datasets are almost never pristine matrices. Measurements fail, users skip survey questions, and database joins produce null entries.

Traditional machine learning algorithms (Linear Models, SVMs, Classical Decision Trees) crash when encountering `NaN`. Data scientists traditionally manage missingness via:
1. **Dropping Observations**: Discarding any row containing a `NaN`. (Destroys valuable sample size and causes severe selection bias).
2. **Mean / Median Imputation**: Replacing missing values with the training column average. (Artificially compresses variance and distorts covariance).
3. **Missingness Indicator Columns**: Creating binary indicator features $\mathbb{I}(x_{ij} = \text{NaN})$. (Doubles feature dimensionality).
4. **Native Algorithmic Routing**: Modern boosted tree algorithms (XGBoost, LightGBM, `HistGradientBoosting`) **learn optimal default routing directions directly during split construction**.

---

### 8.2 How Native Missing-Value Routing Works

During split evaluation for a continuous feature $X_k$ at a tree node:
1. All observations with known values for $X_k$ are enumerated to identify candidate split thresholds.
2. For each candidate threshold $s$, the algorithm evaluates two possibilities for all samples with missing values ($X_k = \text{NaN}$):
   - **Route Missing to Left**: Calculate split gain assuming all missing instances enter the left child.
   - **Route Missing to Right**: Calculate split gain assuming all missing instances enter the right child.
3. The algorithm selects whichever split threshold **and** default missing direction $(\text{threshold}^*, \text{direction}^*)$ maximizes the regularized split gain!
4. During testing and production inference, whenever a sample has a missing value for $X_k$, it automatically follows the learned default direction.

```
                  [ Feature X_k <= 3.5 ? ]
                  /                      \
                 /                        \
           (YES or NaN)                   (NO)
          [ Left Child ]             [ Right Child ]
```

---

### 8.3 Controlled Benchmark: Imputation Pipeline vs. Native Routing
"""))

    # Code Cell: Benchmark Imputation vs Native Missing Handling
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor, HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, mean_absolute_error, r2_score

# Step 1: Synthesize a regression dataset with 2,500 samples
rng = np.random.default_rng(42)
n_miss = 2500
p_miss = 8

X_pure = rng.normal(0, 1, size=(n_miss, p_miss))
y_pure = (
    2.5 * X_pure[:, 0] +
    1.8 * (X_pure[:, 1] ** 2) -
    2.0 * np.sin(X_pure[:, 2]) +
    1.2 * X_pure[:, 3] +
    rng.normal(0, 0.7, size=n_miss)
)

# Step 2: Inject 15% Missing Values (NaN) across features 0, 1, and 2
X_missing = X_pure.copy()
mask_nan = rng.random(size=X_missing.shape) < 0.15
X_missing[mask_nan] = np.nan

print(f"Total entries: {X_missing.size} | Injected NaNs: {np.isnan(X_missing).sum()} ({np.isnan(X_missing).mean()*100:.1f}%)")

# Strict 80/20 train/test partition
X_tr_m, X_te_m, y_tr_m, y_te_m = train_test_split(X_missing, y_pure, test_size=0.20, random_state=42)

# -----------------------------------------------------------------------------
# APPROACH A: Leakage-Safe Pipeline with Median Imputation + Classical GBR
# -----------------------------------------------------------------------------
pipeline_impute = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.08, max_depth=3, random_state=42
    ))
])
pipeline_impute.fit(X_tr_m, y_tr_m)
y_pred_impute = pipeline_impute.predict(X_te_m)

rmse_impute = root_mean_squared_error(y_te_m, y_pred_impute)
mae_impute = mean_absolute_error(y_te_m, y_pred_impute)
r2_impute = r2_score(y_te_m, y_pred_impute)

# -----------------------------------------------------------------------------
# APPROACH B: Native Algorithmic Missing-Value Routing via HistGradientBoosting
# -----------------------------------------------------------------------------
hist_native = HistGradientBoostingRegressor(
    max_iter=100, learning_rate=0.08, max_depth=3, random_state=42
)
# Fits directly on raw arrays containing np.nan without crashing!
hist_native.fit(X_tr_m, y_tr_m)
y_pred_native = hist_native.predict(X_te_m)

rmse_native = root_mean_squared_error(y_te_m, y_pred_native)
mae_native = mean_absolute_error(y_te_m, y_pred_native)
r2_native = r2_score(y_te_m, y_pred_native)

# Display comparative benchmark
df_missing_bm = pd.DataFrame([
    {
        "Strategy": "Approach A: SimpleImputer (Median) + Classical GBR",
        "Missing Handling": "Replaces NaNs with training median",
        "Test RMSE": round(rmse_impute, 4),
        "Test MAE": round(mae_impute, 4),
        "Test R^2": round(r2_impute, 4)
    },
    {
        "Strategy": "Approach B: HistGradientBoosting (Native Routing)",
        "Missing Handling": "Learns optimal branch direction per split",
        "Test RMSE": round(rmse_native, 4),
        "Test MAE": round(mae_native, 4),
        "Test R^2": round(r2_native, 4)
    }
])

print("=" * 90)
print("MISSING-VALUE BENCHMARK: IMPUTATION PIPELINE VS. NATIVE ROUTING")
print("=" * 90)
display(df_missing_bm)
"""))

    # Leakage Prevention Checklist Markdown
    cells.append(("markdown", r"""### 8.4 Checklist for Avoiding Data Leakage During Imputation

```
  [ ] 1. NEVER impute before train/test splitting.
  [ ] 2. ALWAYS encapsulate imputer inside a scikit-learn Pipeline.
  [ ] 3. Fit imputer statistics (mean, median, mode) strictly on training folds.
  [ ] 4. Only call .transform() on validation and test sets.
  [ ] 5. For time-series, impute using forward-fill or backward rolling windows only.
  [ ] 6. Audit transformed matrices to ensure zero NaN values remain if using non-native models.
  [ ] 7. When using HistGradientBoosting or XGBoost, leverage native routing to preserve missingness signal.
```
"""))

    return cells
