"""part10_tuning_importance_interpretability.py
Week 10 Day 70 - Part 10: Section 11 Hyperparameter Tuning & Section 12 Feature Importance
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 11 Hyperparameter Tuning
    md_sec11 = """# Section 11 — Hyperparameter Tuning: Principled Optimization Strategies

Hyperparameter tuning in advanced gradient boosting requires balancing learning capacity against variance:

### LightGBM Tuning Hierarchy:
1. **Capacity & Topology:** Set `max_depth` (e.g. 6 to 8) and `num_leaves` strictly smaller than $2^{\\text{max\\_depth}}$ (e.g. 31 to 63).
2. **Leaf Regularization Anchor:** Tune `min_child_samples` (`min_data_in_leaf`). If the training loss drops to zero while validation loss degrades, increase `min_child_samples` from 20 to 50 or 100.
3. **Stochastic Regularization:** Set `subsample=0.8` and `colsample_bytree=0.8` to decorrelate individual trees.
4. **Step Size & Iteration Budget:** Lower `learning_rate` to $0.03 - 0.05$ and increase `n_estimators`, controlling termination via `early_stopping_rounds`.

### CatBoost Tuning Hierarchy:
1. **Tree Depth:** Because CatBoost uses symmetric trees, `depth` controls $2^{\\text{depth}}$ leaves globally. Safe values are `depth=4, 6, 8`. A depth of 10 evaluates 1,024 leaves per tree and requires significant memory.
2. **L2 Regularization:** Tune `l2_leaf_reg` (default 3.0, range 1.0 to 20.0) to smooth leaf predictions.
3. **Iterations & Learning Rate:** CatBoost's ordered boosting allows high learning rates without immediate divergence, but standard rates $\\eta \\in [0.03, 0.1]$ with 500 to 2,000 iterations typically yield optimal generalization.

Let us execute a cross-validated hyperparameter search on a pipeline using scikit-learn.
"""
    cells.append(("markdown", md_sec11))

    # Code Cell 12: Cross-Validated Hyperparameter Tuning
    code_cv_tuning = """# Code Cell 12: Cross-Validated Pipeline Hyperparameter Search
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OrdinalEncoder
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error, r2_score

# Use the regression dataset from Capstone 1 (Train partition)
np.random.seed(GLOBAL_SEED)
cv_kf = KFold(n_splits=3, shuffle=True, random_state=GLOBAL_SEED)

# Define Hyperparameter Search Grid for HistGBR
param_grid = {
    'model__max_iter': [100, 180],
    'model__learning_rate': [0.05, 0.1],
    'model__max_leaf_nodes': [25, 45],
    'model__min_samples_leaf': [15, 30]
}

pipe_tune = Pipeline([
    ('prep', ColumnTransformer([
        ('num', 'passthrough', num_cols_reg),
        ('cat', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=np.nan), cat_cols_reg)
    ])),
    ('model', HistGradientBoostingRegressor(
        categorical_features=[4, 5, 6],
        random_state=GLOBAL_SEED
    ))
])

grid_search = GridSearchCV(
    estimator=pipe_tune,
    param_grid=param_grid,
    cv=cv_kf,
    scoring='neg_root_mean_squared_error',
    n_jobs=-1,
    verbose=0
)

print("=" * 85)
print("HYPERPARAMETER GRID SEARCH OPTIMIZATION (3-Fold Cross-Validation)")
print("=" * 85)
print(f"Total Parameter Configurations: {len(param_grid['model__max_iter']) * len(param_grid['model__learning_rate']) * len(param_grid['model__max_leaf_nodes']) * len(param_grid['model__min_samples_leaf'])} (48 total fits)")

t0 = time.perf_counter()
grid_search.fit(X_train_reg, y_train_reg)
tune_duration = time.perf_counter() - t0

best_params = grid_search.best_params_
best_cv_rmse = -grid_search.best_score_

print(f"Grid Search Completed in {tune_duration:.2f} seconds!")
print(f"Optimal 3-Fold CV RMSE: {best_cv_rmse:.4f}")
print("Best Hyperparameter Configuration:")
for k, v in best_params.items():
    print(f"  {k:<28}: {v}")
print("-" * 85)

# Evaluate Tuned Model on Untouched Test Set
best_estimator = grid_search.best_estimator_
tuned_test_preds = best_estimator.predict(X_test_reg)
tuned_test_rmse = root_mean_squared_error(y_test_reg, tuned_test_preds)
tuned_test_r2 = r2_score(y_test_reg, tuned_test_preds)

print(f"Tuned Model Untouched Test RMSE: {tuned_test_rmse:.4f}")
print(f"Tuned Model Untouched Test R^2:  {tuned_test_r2:.4f}")
print("=" * 85)
"""
    cells.append(("code", code_cv_tuning))

    # Markdown Cell 2: Section 12 Feature Importance & Permutation Importance
    md_sec12 = """# Section 12 — Feature Importance and Model Interpretability

## 12.1 The Pitfalls of In-Sample Tree Importance (Split-Count & MDI)

Traditional tree importance metrics can be dangerously misleading:
1. **Split-Count Importance (`frequency`):** Measures how many times a feature is split across all trees.
   - *Flaw:* A continuous feature with thousands of unique values has far more candidate split thresholds than a binary flag. Trees split on it repeatedly even if each split yields negligible loss reduction.
2. **Mean Decrease in Impurity (MDI / `gain`):** Measures the cumulative variance reduction or split gain attributed to each feature on the training set.
   - *Flaw:* MDI is computed **in-sample**. If a feature has high cardinality (e.g. random IDs), the tree splits on it to memorize training noise, falsely attributing enormous MDI importance to a completely irrelevant feature!

---

## 12.2 Permutation Feature Importance: The Gold Standard

**Permutation Feature Importance** measures the true drop in model performance on a **held-out validation or test set** when a single feature's values are randomly shuffled:

$$
I(f) = \\mathcal{L}\\left(y, \\hat{y}_{X^{\\text{perm}(f)}}\\right) - \\mathcal{L}\\left(y, \\hat{y}_X\\right)
$$

### Why Permutation Importance is Superior:
1. **Computed on Unseen Data:** Shuffling a noise feature cannot help the model; if the feature was overfitted, shuffling will produce zero or negative drop in validation score.
2. **Direct Link to Loss Metric:** Importance is directly expressed in units of the target loss (e.g., increase in RMSE or drop in ROC-AUC).
3. **Model-Agnostic:** Applies identically across LightGBM, CatBoost, Scikit-Learn, and Neural Networks.

Let us compute and plot permutation feature importances on our untouched test set.
"""
    cells.append(("markdown", md_sec12))

    # Code Cell 13: Permutation Importance Computation and Boxplot
    code_perm_imp = """# Code Cell 13: Permutation Feature Importance Computation and Boxplot
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

# Compute permutation importance on the untouched test holdout
perm_results = permutation_importance(
    estimator=best_estimator,
    X=X_test_reg,
    y=y_test_reg,
    scoring='neg_root_mean_squared_error',
    n_repeats=10,
    random_state=GLOBAL_SEED,
    n_jobs=-1
)

feature_names = list(X_test_reg.columns)
# Convert negative RMSE drop to positive RMSE increase
perm_means = -perm_results.importances_mean
perm_stds = perm_results.importances_std

# Sort features by mean importance in descending order
sorted_idx = np.argsort(perm_means)[::-1]
sorted_features = [feature_names[i] for i in sorted_idx]
sorted_importances = -perm_results.importances[sorted_idx] # Shape: (n_features, n_repeats)

print("=" * 85)
print("PERMUTATION FEATURE IMPORTANCE AUDIT (Evaluated on Untouched Test Set)")
print("=" * 85)
for rank, idx in enumerate(sorted_idx, start=1):
    feat = feature_names[idx]
    mean_drop = -perm_results.importances_mean[idx]
    std_drop = perm_results.importances_std[idx]
    print(f"Rank {rank:<2} | {feat:<18}: +{mean_drop:.4f} (+/- {std_drop:.4f}) Test RMSE increase when shuffled")
print("-" * 85)

# Plot Permutation Importance Boxplot
fig, ax = plt.subplots(figsize=(10, 5))
# Horizontal boxplot
ax.boxplot(
    sorted_importances[::-1].T,
    vert=False,
    tick_labels=sorted_features[::-1],
    patch_artist=True,
    boxprops=dict(facecolor='lightblue', color='blue', alpha=0.7),
    medianprops=dict(color='red', linewidth=1.5)
)
ax.set_title("Permutation Feature Importance (Increase in Test RMSE When Shuffled)")
ax.set_xlabel("Increase in Test Set RMSE (days)")
ax.set_ylabel("Predictor Features")
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
"""
    cells.append(("code", code_perm_imp))

    # Markdown Cell 3: Responsible Feature Interpretation Checklist
    md_imp_checklist = """### Responsible Feature Interpretation Checklist

- [ ] **Distinguish Predictive Importance from Causality:**
  Just because `vibration` has high permutation importance does not mean altering vibration alone will cure turbine degradation. Permutation importance identifies statistical dependence, not counterfactual physical causation.
- [ ] **Beware of Correlated Features (Collinearity):**
  When two features are highly correlated (e.g., $X_1 \\approx X_2$), the tree can split on either feature arbitrarily. When $X_1$ is shuffled, $X_2$ preserves the predictive signal, causing the measured permutation importance of both features to appear deceptively low!
- [ ] **Never Use In-Sample MDI on High-Cardinality Categoricals:**
  Always verify categorical importance using out-of-sample permutation testing to confirm that the feature is genuinely predictive rather than an artifact of training memorization.
"""
    cells.append(("markdown", md_imp_checklist))

    return cells
