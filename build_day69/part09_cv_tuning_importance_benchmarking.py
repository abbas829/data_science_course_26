"""
part09_cv_tuning_importance_benchmarking.py
Sections 15, 16 & 17: Cross-Validation Tuning, Feature Importance Diagnostics, and Model Benchmarking
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 15: CROSS-VALIDATION AND HYPERPARAMETER TUNING
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 15 — Cross-Validation and Hyperparameter Tuning

### 15.1 Principled Search Space Design and the Danger of Validation Overfitting

In hyperparameter tuning, running an unconstrained Cartesian grid of 1,000 combinations risks two distinct failure modes:
1. **Computational Waste**: Evaluating degenerate or highly redundant configurations.
2. **Validation Overfitting**: Selecting hyperparameters that capitalize on stochastic noise in validation folds, degrading out-of-sample test generalization.

#### Best Practices for GBDT Tuning:
- **Phase 1: Capacity & Regularization**: Tune `max_depth` (or `max_leaf_nodes`) and `l2_regularization` (or $\lambda$).
- **Phase 2: Step Size & Budget**: Pair a conservative learning rate ($\eta \in [0.03, 0.08]$) with early stopping.
- **Phase 3: Stochastic Regularization**: Test `subsample` ($\{0.7, 0.85, 1.0\}$).
"""))

    # Code Cell: Systematic tuning with GridSearchCV
    cells.append(("code", r"""import numpy as np
import pandas as pd
import time
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# Define high-impact, compact search grid
param_grid = {
    "max_depth": [3, 4],
    "l2_regularization": [0.0, 1.0, 10.0],
    "learning_rate": [0.05, 0.10]
}

# 3-Fold Cross-Validation on the training partition
cv_strat = KFold(n_splits=3, shuffle=True, random_state=42)

grid_engine = GridSearchCV(
    estimator=HistGradientBoostingRegressor(max_iter=100, random_state=42),
    param_grid=param_grid,
    scoring="neg_root_mean_squared_error",
    cv=cv_strat,
    n_jobs=-1,
    return_train_score=True
)

print("Executing GridSearchCV across 12 hyperparameter configurations (36 total fits)...")
t_start = time.perf_counter()
grid_engine.fit(X_tr_r, y_tr_r)
tune_time = time.perf_counter() - t_start

print(f"Grid search completed in {tune_time:.2f} seconds!")
print(f"Optimal Parameters: {grid_engine.best_params_}")
print(f"Best CV RMSE:       {-grid_engine.best_score_:.4f}")

# Final Unbiased Evaluation on Untouched Test Set
best_tuned_model = grid_engine.best_estimator_
y_final_tuned_test = best_tuned_model.predict(X_te_r)
final_tuned_rmse = root_mean_squared_error(y_te_r, y_final_tuned_test)
final_tuned_r2 = r2_score(y_te_r, y_final_tuned_test)

print(f"\nFinal Test Set Generalization (Untouched Partition):")
print(f"  Test RMSE: {final_tuned_rmse:.4f}")
print(f"  Test R^2:  {final_tuned_r2:.4f}")
"""))

    # -------------------------------------------------------------------------
    # SECTION 16: FEATURE IMPORTANCE AND MODEL INTERPRETATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 16 — Feature Importance and Model Interpretation

### 16.1 Impurity-Based vs. Permutation Feature Importance

In tree ensembles, feature importance can be evaluated via:
1. **Impurity / Gain-Based Importance**: Measures the sum of split gains accumulated by feature $k$ across all trees.
   - **Critical Vulnerability**: Evaluated on the training set. If a tree overfits, noisy features receive artificially high gain. Furthermore, collinear features split their importance scores.
2. **Permutation Importance**: Shuffles feature $k$ on **held-out validation or test data**, measuring the resulting drop in generalization performance ($R^2$ or negative RMSE).
   - **Primary Advantage**: Evaluated strictly out-of-sample. If a feature was merely memorized training noise, shuffling it causes zero degradation on test data, exposing its true unimportance.
"""))

    # Code Cell: Permutation Importance Plotting
    cells.append(("code", r"""import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

# Compute permutation importance on the untouched test partition
perm_res = permutation_importance(
    best_tuned_model, X_te_r, y_te_r,
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

sorted_importances_idx = perm_res.importances_mean.argsort()

fig, ax = plt.subplots(figsize=(9, 5))
ax.boxplot(
    perm_res.importances[sorted_importances_idx].T,
    vert=False,
    tick_labels=X_reg_raw.columns[sorted_importances_idx]
)
ax.set_title("Permutation Feature Importance on Untouched Holdout Test Partition")
ax.set_xlabel("Drop in R^2 Score When Feature is Shuffled")
ax.grid(True)
plt.tight_layout()
plt.show()
"""))

    # -------------------------------------------------------------------------
    # SECTION 17: MODEL BENCHMARKING AND SELECTION FRAMEWORK
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 17 — Model Benchmarking and Selection Framework

### 17.1 Systematic Benchmark: Baselines to Modern Ensembles

We benchmark four primary regression architectures on an identical train/test split:
1. `DummyRegressor`: Unconditional baseline.
2. `RandomForestRegressor`: Parallel bagging ensemble.
3. `GradientBoostingRegressor`: Classical first-order GBDT.
4. `HistGradientBoostingRegressor`: Modern second-order histogram-based boosting.
"""))

    # Code Cell: Systematic Benchmark Suite
    cells.append(("code", r"""from sklearn.ensemble import RandomForestRegressor

benchmark_suite = {
    "1. Dummy Baseline": DummyRegressor(strategy="mean"),
    "2. Random Forest (100 Trees)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1))
    ]),
    "3. Classical GBR (100 Trees)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", GradientBoostingRegressor(n_estimators=100, learning_rate=0.08, max_depth=4, random_state=42))
    ]),
    "4. HistGradientBoosting (100 Trees)": HistGradientBoostingRegressor(
        max_iter=100, learning_rate=0.08, max_depth=4, random_state=42
    )
}

benchmark_rows = []

for name, est in benchmark_suite.items():
    # Measure fit time
    t0 = time.perf_counter()
    est.fit(X_tr_r, y_tr_r)
    fit_duration = time.perf_counter() - t0
    
    # Measure inference time (latency per 1000 samples)
    t0 = time.perf_counter()
    preds = est.predict(X_te_r)
    pred_latency_ms = (time.perf_counter() - t0) * 1000.0 / len(X_te_r) * 1000.0
    
    rmse_score = root_mean_squared_error(y_te_r, preds)
    mae_score = mean_absolute_error(y_te_r, preds)
    r2_val = r2_score(y_te_r, preds)
    
    benchmark_rows.append({
        "Model Architecture": name,
        "Fit Time (s)": round(fit_duration, 3),
        "Inference Latency (ms/1k)": round(pred_latency_ms, 3),
        "Test RMSE": round(rmse_score, 4),
        "Test MAE": round(mae_score, 4),
        "Test R^2": round(r2_val, 4)
    })

df_suite = pd.DataFrame(benchmark_rows)
print("=" * 95)
print("COMPREHENSIVE MODEL BENCHMARKING SUITE")
print("=" * 95)
display(df_suite)
"""))

    # Decision Matrix Markdown
    cells.append(("markdown", r"""### 17.2 The Enterprise Decision Matrix: Selecting the Right Algorithm

```
                 [ What is your dataset scale and structure? ]
                                       │
         ┌─────────────────────────────┼─────────────────────────────┐
         ▼                             ▼                             ▼
   Small Data (< 10k)          Large Tabular (> 50k)         Heavy Categoricals
   No Missing Values           Sparsity / Scale Limits       High Cardinality IDs
         │                             │                             │
         ▼                             ▼                             ▼
   [ Classical GBDT / RF ]      [ LightGBM / HistGBDT ]       [ CatBoost ]
   - Exact sorting              - Histogram binning (256)     - Ordered Target Stats
   - Maximum threshold precision - Leaf-wise fast growth      - No target leakage
   - Simple deployment          - Sub-second training         - Symmetrical trees
```
"""))

    return cells
