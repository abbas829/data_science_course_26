"""
part07_ecosystem_comparison.py
Section 12: Conceptual and Practical Comparison of Classical GBDT, HistGBDT, XGBoost, LightGBM, and CatBoost
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 12: THE BIG THREE BOOSTING ECOSYSTEM
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 12 — The Modern Boosting Ecosystem: XGBoost, LightGBM, CatBoost, and Scikit-Learn

### 12.1 The Architectural Taxonomy of Tree Boosting

In modern applied machine learning, four distinct paradigms dominate tabular modeling benchmarks:
1. **Classical Scikit-Learn GBDT**: Jerome Friedman's original first-order greedy algorithm with exact continuous sorting.
2. **XGBoost (Extreme Gradient Boosting)**: Second-order Newton optimization, explicit leaf regularization ($\gamma, \lambda, \alpha$), and weighted quantile sketches.
3. **LightGBM (Light Gradient Boosting Machine)**: Highly optimized histogram binning, **leaf-wise (best-first)** tree growth, Gradient-Based One-Side Sampling (GOSS), and Exclusive Feature Bundling (EFB).
4. **CatBoost (Categorical Boosting)**: **Ordered Boosting** to eliminate target leakage, native ordered categorical encoding, and **oblivious (symmetric)** decision trees.

---

### 12.2 Comprehensive Architectural Comparison Matrix

| Dimension | Scikit-Learn Classical GBDT | Scikit-Learn HistGBDT | XGBoost | LightGBM | CatBoost |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Optimization Order** | First-Order (Gradients only) | Second-Order Newton Approximation | Exact Second-Order (Gradients + Hessians) | Second-Order (Gradients + Hessians) | Second-Order (Newton & Natural Gradient) |
| **Split Finding** | Exact Sorting ($O(n \log n)$) | Histogram Binning (256 bins) | Exact Greedy & Approx Histogram | Histogram Binning (Default 255 bins) | Histogram Binning (Default 254 bins) |
| **Tree Growth Strategy** | **Level-wise** (depth-first) | **Depth-wise** / **Leaf-wise** | **Level-wise** (depth-first) | **Leaf-wise** (best-first by split gain) | **Symmetric (Oblivious)** trees |
| **Primary Regularizers** | `max_depth`, `subsample` | `l2_regularization`, `min_samples_leaf` | $\gamma$ (gamma), $\lambda$ (L2), $\alpha$ (L1) | `lambda_l1`, `lambda_l2`, `min_child_samples` | `l2_leaf_reg`, `depth` |
| **Missing Values** | Crashes; requires prior imputer | Native routing (Bin 255) | Native algorithmic branch routing | Native algorithmic branch routing | Native routing (Min, Max, or separate bin) |
| **Categorical Support** | Requires manual One-Hot encoding | Native experimental categories | Native experimental (`enable_categorical=True`) | Native histogram binning for categories | **Industry Gold Standard** (Ordered Target Stats) |
| **Target Leakage Defense** | None | None | None | None | **Ordered Boosting** (time-permutations) |
| **Optimal Scale** | Small datasets ($n < 10,000$) | Medium/Large ($n \ge 10,000$) | All scales ($10^3$ to $10^7+$) | Ultra-large ($10^5$ to $10^8+$) | High-cardinality categorical datasets |

---

### 12.3 Deep Conceptual Dive into Advanced Mechanisms

#### 1. LightGBM: Leaf-Wise Tree Growth vs. Level-Wise Tree Growth
- **Level-Wise (Depth-Wise)**: Grows trees level-by-level, splitting all leaves at depth $d$ before moving to depth $d+1$. Maintains a balanced tree structure and curbs variance.
- **Leaf-Wise (Best-First)**: Evaluates all current leaves and splits **only the single leaf that achieves the maximum split gain**, regardless of its depth. Leaf-wise growth achieves substantially lower training loss with fewer total leaves, but requires strict regularization (`max_depth`, `num_leaves`) to prevent deep, asymmetric branches from overfitting.
- **GOSS (Gradient-Based One-Side Sampling)**: Retains all instances with large gradients (high error) and randomly downsamples instances with small gradients (low error), scaling their weights to maintain unbiased loss expectations.
- **EFB (Exclusive Feature Bundling)**: Merges mutually exclusive sparse features (e.g., one-hot features that never take non-zero values simultaneously) into single dense feature bundles.

#### 2. CatBoost: Ordered Boosting and Oblivious Trees
- **The Prediction Shift Problem**: In standard boosting, the pseudo-residual $r_i$ for sample $i$ is calculated using a model $F_{m-1}$ trained on the dataset containing sample $i$, inducing subtle target leakage.
- **Ordered Boosting**: Maintains $n$ independent models trained on random permutations of the data, ensuring the residual for sample $i$ is evaluated strictly using a model trained on samples preceding $i$ in the permutation.
- **Symmetric (Oblivious) Trees**: Every internal node at depth $d$ uses the **exact same feature and split threshold**. Oblivious trees act as index lookup tables, preventing overfitting and enabling blazing-fast hardware SIMD inference execution.
"""))

    # Code Cell: Guarded optional demonstrations for XGBoost, LightGBM, and CatBoost
    cells.append(("code", r"""import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error, r2_score

# Generate benchmark dataset
rng = np.random.default_rng(42)
X_eco = rng.normal(0, 1, size=(1500, 8))
y_eco = 2.0 * X_eco[:, 0] ** 2 + 1.5 * np.sin(X_eco[:, 1]) - 1.2 * X_eco[:, 2] + rng.normal(0, 0.5, size=1500)

X_tr_e, X_te_e, y_tr_e, y_te_e = train_test_split(X_eco, y_eco, test_size=0.20, random_state=42)

ecosystem_records = []

# -----------------------------------------------------------------------------
# 1. OPTIONAL: XGBOOST DEMONSTRATION
# -----------------------------------------------------------------------------
try:
    import xgboost as xgb
    xgb_reg = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.08,
        max_depth=3,
        reg_lambda=1.0,
        gamma=0.5,
        random_state=42
    )
    xgb_reg.fit(X_tr_e, y_tr_e)
    xgb_preds = xgb_reg.predict(X_te_e)
    ecosystem_records.append({
        "Engine": "XGBoost (xgb.XGBRegressor)",
        "Version": xgb.__version__,
        "Test RMSE": round(root_mean_squared_error(y_te_e, xgb_preds), 4),
        "Test R^2": round(r2_score(y_te_e, xgb_preds), 4),
        "Status": "Executed Cleanly"
    })
except ImportError:
    ecosystem_records.append({
        "Engine": "XGBoost", "Version": "N/A", "Test RMSE": "N/A", "Test R^2": "N/A",
        "Status": "Skipped (Package not installed - optional)"
    })

# -----------------------------------------------------------------------------
# 2. OPTIONAL: LIGHTGBM DEMONSTRATION
# -----------------------------------------------------------------------------
try:
    import lightgbm as lgb
    lgb_reg = lgb.LGBMRegressor(
        n_estimators=100,
        learning_rate=0.08,
        num_leaves=15,
        random_state=42,
        verbosity=-1
    )
    lgb_reg.fit(X_tr_e, y_tr_e)
    lgb_preds = lgb_reg.predict(X_te_e)
    ecosystem_records.append({
        "Engine": "LightGBM (lgb.LGBMRegressor)",
        "Version": lgb.__version__,
        "Test RMSE": round(root_mean_squared_error(y_te_e, lgb_preds), 4),
        "Test R^2": round(r2_score(y_te_e, lgb_preds), 4),
        "Status": "Executed Cleanly"
    })
except ImportError:
    ecosystem_records.append({
        "Engine": "LightGBM", "Version": "N/A", "Test RMSE": "N/A", "Test R^2": "N/A",
        "Status": "Skipped (Package not installed - optional)"
    })

# -----------------------------------------------------------------------------
# 3. OPTIONAL: CATBOOST DEMONSTRATION
# -----------------------------------------------------------------------------
try:
    import catboost as cb
    cb_reg = cb.CatBoostRegressor(
        iterations=100,
        learning_rate=0.08,
        depth=4,
        random_seed=42,
        verbose=0
    )
    cb_reg.fit(X_tr_e, y_tr_e)
    cb_preds = cb_reg.predict(X_te_e)
    ecosystem_records.append({
        "Engine": "CatBoost (cb.CatBoostRegressor)",
        "Version": cb.__version__,
        "Test RMSE": round(root_mean_squared_error(y_te_e, cb_preds), 4),
        "Test R^2": round(r2_score(y_te_e, cb_preds), 4),
        "Status": "Executed Cleanly"
    })
except ImportError:
    ecosystem_records.append({
        "Engine": "CatBoost", "Version": "N/A", "Test RMSE": "N/A", "Test R^2": "N/A",
        "Status": "Skipped (Package not installed - optional)"
    })

print("=" * 85)
print("OPTIONAL ADVANCED BOOSTING ECOSYSTEM AUDIT")
print("=" * 85)
display(pd.DataFrame(ecosystem_records))
"""))

    return cells
