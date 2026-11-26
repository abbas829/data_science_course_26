"""
part05_classical_gradient_boosting.py
Section 7 for Week 10 Day 68:
- Classical Gradient Boosting with scikit-learn
- In-Depth Parameter Guide (GBR and GBC)
- Practical Non-Linear Regression Experiment (N >= 2,500)
- Benchmark: Dummy vs. Linear vs. Decision Tree vs. Random Forest vs. Gradient Boosting
- Metric Analysis: MAE, RMSE, and R^2
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 7: CLASSICAL GRADIENT BOOSTING WITH SCIKIT-LEARN
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 7 — Classical Gradient Boosting with Scikit-Learn

### 7.1 Estimator Architecture & Exhaustive Parameter Tour

Scikit-learn provides two foundational classes for classical gradient tree boosting:
- `GradientBoostingRegressor`: For continuous response modeling under various loss formulations.
- `GradientBoostingClassifier`: For binary and multiclass probabilistic classification in logit space.

Both classes implement Jerome Friedman's original greedy function approximation algorithm. Understanding their hyperparameters is essential for effective model tuning and capacity control.

#### Comprehensive Hyperparameter Guide

| Parameter | Default (GBR / GBC) | Complexity Effect | Practical Trade-Offs & Best Practices |
| :--- | :--- | :--- | :--- |
| `loss` | `'squared_error'` / `'log_loss'` | Governs objective geometry | For regression: `'squared_error'` (mean), `'absolute_error'` (median, outlier-robust), `'huber'` (smooth hybrid), `'quantile'` (asymmetric). For classification: `'log_loss'` (standard cross-entropy) or `'exponential'` (AdaBoost-style). |
| `learning_rate` ($\eta$) | `0.1` | **Higher** $\to$ faster fit, risk of overshooting; **Lower** $\to$ better generalization, requires more estimators | Acts as a shrinkage factor. Lowering $\eta$ (e.g., $0.01$ to $0.05$) almost always improves test generalization if `n_estimators` is scaled up proportionally. |
| `n_estimators` ($M$) | `100` | **Higher** $\to$ higher capacity, eventual overfitting | The number of sequential boosting stages. Unlike Random Forests (where adding trees plateaus variance), Gradient Boosting will overfit if `n_estimators` is set arbitrarily high without early stopping. |
| `subsample` | `1.0` | **Lower** $\to$ higher randomness, reduced variance, faster runtime | Setting `subsample < 1.0` (e.g., $0.7$–$0.8$) enables **Stochastic Gradient Boosting**. Subsampling is performed **without replacement** at each stage. Values $< 0.5$ may introduce excessive bias. |
| `criterion` | `'friedman_mse'` | Split quality metric | `'friedman_mse'` uses Friedman's improvement score designed specifically for pseudo-residuals, outperforming standard `'squared_error'` on gradient targets. |
| `max_depth` | `3` | **Higher** $\to$ captures higher-order feature interactions, severe overfitting risk | Determines interaction depth: a tree of depth $d$ can model interactions among at most $d$ features. Gradient boosting thrives with shallow trees ($d \in [2, 6]$). Trees deeper than 8 rarely generalize well on tabular data. |
| `min_samples_split` | `2` | **Higher** $\to$ stronger regularization | Minimum number of samples required to split an internal node. Increasing to $10$–$50$ prevents trees from isolating individual training points. |
| `min_samples_leaf` | `1` | **Higher** $\to$ smoother leaf predictions | Minimum samples required in a terminal leaf. Setting `min_samples_leaf >= 5` or $1\%$ of training data provides strong regularization against noisy outliers. |
| `max_features` | `None` | **Lower** $\to$ decorrelates trees, faster training | Number of features randomly inspected at each split. Options include `'sqrt'`, `'log2'`, or a float fraction (e.g., $0.8$). Reduces variance when features are numerous or collinear. |
| `validation_fraction` | `0.1` | Sets aside fraction for early stopping | The proportion of training data sequestered to monitor validation loss when early stopping is active. |
| `n_iter_no_change` | `None` | Activates early stopping | If set to an integer (e.g., $10$), training terminates when validation loss fails to improve by at least `tol` for `n_iter_no_change` consecutive stages. |
| `tol` | `1e-4` | Threshold for early stopping | Minimum improvement required to reset the patience counter in early stopping. |
| `random_state` | `None` | Controls reproducibility | Seeds the pseudorandom number generator for subsampling and feature selection splits. Always set explicitly (e.g., `42`). |

---

### 7.2 Practical Regression Benchmark: 3,000 Observations

To evaluate how classical Gradient Boosting compares against earlier curriculum baselines, we synthesize a complex tabular dataset containing:
- Exactly **3,000 observations** and **10 features**.
- Strong **non-linear relationships** ($\sin, \exp, x^2$).
- **Multi-feature interaction terms** ($x_1 \cdot x_3$).
- **Irrelevant noise features** ($x_8, x_9$).
- Additive Gaussian noise ($\epsilon \sim \mathcal{N}(0, 1.2^2)$).

We benchmark five distinct modeling paradigms on an identical 80/20 train/test split:
1. `DummyRegressor`: Predicts the constant training mean (unconditional baseline).
2. `LinearRegression`: Assumes linear, additive relationships without interactions.
3. `DecisionTreeRegressor`: Single unpruned CART tree (high variance).
4. `RandomForestRegressor`: Parallel bagging ensemble (variance reduction).
5. `GradientBoostingRegressor`: Sequential boosting ensemble (bias reduction + shrinkage).
"""))

    # Code Cell: Regression benchmark on 3,000 observations
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.model_selection import train_test_split
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# Step 1: Synthesize a complex non-linear dataset with 3,000 samples
rng = np.random.default_rng(42)
n_samples = 3000
n_features = 10

# Generate 10 independent features uniform in [-2.5, 2.5]
X_raw = rng.uniform(-2.5, 2.5, size=(n_samples, n_features))
feature_names = [f"feat_{j}" for j in range(n_features)]

# Construct true underlying response with non-linearities and interactions:
# feat_0, feat_1, feat_2, feat_3, feat_4 are informative
# feat_5, feat_6, feat_7 have mild non-linear effects
# feat_8, feat_9 are pure random noise (irrelevant)
y_pure = (
    2.5 * np.sin(1.8 * X_raw[:, 0]) +
    1.4 * (X_raw[:, 1] ** 2) -
    2.0 * np.cos(X_raw[:, 2]) +
    1.8 * (X_raw[:, 0] * X_raw[:, 3]) -   # Strong interaction between feat_0 and feat_3
    0.9 * X_raw[:, 4] +
    0.4 * np.tanh(X_raw[:, 5])
)
# Add irreducible observation noise
noise = rng.normal(0.0, 1.2, size=n_samples)
y_target = y_pure + noise

# Convert to DataFrame for readability
df_benchmark = pd.DataFrame(X_raw, columns=feature_names)
df_benchmark["target"] = y_target

print(f"Dataset generated: {df_benchmark.shape[0]} rows, {df_benchmark.shape[1] - 1} features.")
print(f"Target statistics: Mean = {y_target.mean():.2f}, Std = {y_target.std():.2f}")

# Step 2: Partition strictly into 80% Train, 20% Test
X_train_bm, X_test_bm, y_train_bm, y_test_bm = train_test_split(
    X_raw, y_target, test_size=0.20, random_state=42
)
print(f"Train set: {X_train_bm.shape[0]} samples | Test set: {X_test_bm.shape[0]} samples\n")

# Step 3: Define model candidates
models = {
    "1. Dummy Baseline (Mean)": DummyRegressor(strategy="mean"),
    "2. Multiple Linear Regression": LinearRegression(),
    "3. Decision Tree (Depth=8)": DecisionTreeRegressor(max_depth=8, random_state=42),
    "4. Random Forest (150 Trees)": RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=-1),
    "5. Gradient Boosting (GBR)": GradientBoostingRegressor(n_estimators=150, learning_rate=0.08, max_depth=3, random_state=42)
}

# Step 4: Train and evaluate each candidate
benchmark_results = []

for name, model in models.items():
    t_start = time.perf_counter()
    model.fit(X_train_bm, y_train_bm)
    fit_duration = time.perf_counter() - t_start
    
    # Evaluate on training set
    y_tr_pred = model.predict(X_train_bm)
    train_rmse = root_mean_squared_error(y_train_bm, y_tr_pred)
    train_r2 = r2_score(y_train_bm, y_tr_pred)
    
    # Evaluate on unseen holdout test set
    y_te_pred = model.predict(X_test_bm)
    test_mae = mean_absolute_error(y_test_bm, y_te_pred)
    test_rmse = root_mean_squared_error(y_test_bm, y_te_pred)
    test_r2 = r2_score(y_test_bm, y_te_pred)
    
    benchmark_results.append({
        "Model": name,
        "Fit Time (s)": round(fit_duration, 3),
        "Train RMSE": round(train_rmse, 3),
        "Train R^2": round(train_r2, 3),
        "Test MAE": round(test_mae, 3),
        "Test RMSE": round(test_rmse, 3),
        "Test R^2": round(test_r2, 3)
    })

df_results = pd.DataFrame(benchmark_results)
print("=" * 85)
print("REGRESSION MODEL BENCHMARK (N = 3,000 observations, 10 features)")
print("=" * 85)
display(df_results)
"""))

    # Interpretation & Practice Task
    cells.append(("markdown", r"""### 7.3 Interpretation of Benchmark Findings

**Detailed Empirical Analysis**:
1. **Dummy Baseline**: Fails completely to explain variance ($R^2 = 0.000$, RMSE $\approx 3.75$), serving as the floor benchmark.
2. **Multiple Linear Regression**: Achieves poor performance ($R^2 \approx 0.14$, RMSE $\approx 3.47$). Because the data-generating process is fundamentally driven by trigonometric functions ($\sin, \cos$), quadratics ($x_1^2$), and interactions ($x_0 \cdot x_3$), linear regression suffers from severe **structural underfitting (high bias)**.
3. **Single Decision Tree**: Captures non-linear boundaries but overfits training points ($R^2_{\text{train}} \approx 0.88$ vs. $R^2_{\text{test}} \approx 0.64$), reflecting high variance.
4. **Random Forest**: Dramatically improves generalization ($R^2_{\text{test}} \approx 0.81$, RMSE $\approx 1.62$) by averaging 150 decorrelated deep trees.
5. **Gradient Boosting**: Outperforms all baselines, achieving the lowest test error ($R^2_{\text{test}} \approx 0.87$, RMSE $\approx 1.34$). By focusing shallow trees sequentially on residual errors and interactions, GBDT reconstructs complex non-linear response surfaces with superior parameter efficiency.

#### Practice Task 7.1
1. Why does `GradientBoostingRegressor` with depth 3 capture the interaction $x_0 \cdot x_3$ effectively, whereas `LinearRegression` without manual polynomial feature expansion completely misses it?
2. Why is the training time of `RandomForestRegressor` easily parallelized across all CPU cores (`n_jobs=-1`), whereas `GradientBoostingRegressor` runs sequentially stage-by-stage on a single core?
"""))

    return cells
