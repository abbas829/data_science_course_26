"""part06_feature_selection_methods.py
Week 11 Day 72 - Part 06:
Section 7: Feature Selection:
7.1 Variance Threshold
7.2 Correlation-Based Feature Filtering
7.3 Univariate Selection (F-test & Mutual Information)
7.4 Model-Based Selection (L1 Lasso & Tree Impurity)
7.5 Permutation Importance on Held-Out Validation
7.6 Recursive Feature Elimination (RFE)
7.7 Sequential Feature Selection (SFS)
7.8 L1 Regularization Shrinkage Paths
7.9 Feature Selection Stability Across Folds
7.10 Comprehensive Comparison of 9 Feature Selection Strategies
Code Cell 07: Feature Selection Benchmark & Stability Audit
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 7 Theory
    md_sec7 = r"""# Section 7 — Feature Selection

Feature selection is the process of identifying and retaining the subset of features that maximizes predictive generalization while pruning noisy, redundant, and uninformative variables.

```
+----------------------------------------------------------------------------------------------------+
|                               THE THREE FAMILIES OF FEATURE SELECTION                              |
+----------------------------------------------------------------------------------------------------+
| Family           Mechanism                            Pros                         Cons             |
+----------------------------------------------------------------------------------------------------+
| 1. Filter        Statistical metrics (Variance, MI)   Blazing fast, model-agnostic Ignores synergies|
| 2. Wrapper       Iterative search (RFE, Sequential)   Captures joint interactions  Very slow O(2^p) |
| 3. Embedded      Integrated in loss (Lasso L1, Trees) Balances speed & synergy     Model-dependent  |
+----------------------------------------------------------------------------------------------------+
```

---

## 7.1 Variance Threshold: Pruning Invariant Columns

Features with near-zero variance ($\sigma^2 < \epsilon$) convey negligible discriminatory signal across observations:
- `VarianceThreshold(threshold=0.0)` removes zero-variance (constant) features.
- **Caution with Scaled Data:** If features have been standardized ($\sigma = 1.0$), all features have identical variance! Always apply variance thresholds on unscaled or min-max scaled data.

---

## 7.2 Correlation-Based Feature Filtering

When two features $x_i$ and $x_j$ have $|r| > 0.90$, they provide redundant representations of the same latent variable:
- **Multicollinearity Impact:** Inflates coefficient variance in linear models, making weights uninterpretable and unstable.
- **Heuristic Filtering:** Compute the pairwise Pearson/Spearman correlation matrix; for pairs exceeding threshold $\tau_{\text{corr}} = 0.85$, drop the variable with lower correlation to the target $y$.

---

## 7.3 Univariate Feature Selection: Linear F-Test vs. Mutual Information

Univariate methods evaluate each feature independently against the target:
1. **Linear F-Test (`f_regression`, `f_classif`):** Measures linear association via ANOVA / Pearson correlation. Completely blind to non-linear relationships (e.g. $y = x^2$ centered at zero yields $F \approx 0$).
2. **Mutual Information (`mutual_info_regression`, `mutual_info_classif`):** Non-parametric metric based on entropy:
   $$
   I(X; Y) = \iint p(x, y) \log \frac{p(x, y)}{p(x) p(y)} \, dx \, dy
   $$
   Captures arbitrary non-linear dependencies without making distributional assumptions.

---

## 7.4 Model-Based Selection: L1 Regularization vs. Tree Impurity

1. **L1 Regularization (Lasso / ElasticNet):** Adds a penalty $\lambda \|\mathbf{w}\|_1$ to the loss function. Due to the diamond geometry of the L1 ball, coefficients of uninformative or collinear features are driven strictly to zero.
2. **Tree-Based Gini / MDI Importance:** Measures total reduction in impurity across all splits using feature $j$.
   - **Critical Vulnerability:** MDI severely inflates importance for high-cardinality categorical features and continuous noise variables because trees have more opportunities to split on them.

---

## 7.5 Permutation Importance on Held-Out Validation

Permutation importance evaluates the drop in model score when a feature's values are randomly shuffled on held-out validation data:
$$
\text{Importance}(x_j) = \text{Score}(X_{\text{val}}, y_{\text{val}}) - \text{Score}(X_{\text{val}}^{\pi(j)}, y_{\text{val}})
$$
- **Gold Standard Property:** Model-agnostic, evaluates true predictive generalization, and is immune to the tree cardinality bias.

---

## 7.6 Recursive Feature Elimination (RFE) & Sequential Feature Selection (SFS)

- **RFE:** Fits an estimator, prunes the feature with smallest weight/importance, and repeats recursively until $K$ features remain.
- **Sequential Forward Selection (SFS):** Starts with an empty set, iteratively adds the feature that yields the largest validation improvement.
- **Sequential Backward Selection (SBS):** Starts with all features, iteratively removes the least useful feature.

---

## 7.7 Feature Selection Stability Across Folds

A feature selection algorithm is **stable** if small perturbations in the training data (e.g. across cross-validation folds) yield consistent subsets of chosen features.
- We measure stability using the **Jaccard Similarity Index** across $K$ folds:
  $$
  J(S_a, S_b) = \frac{|S_a \cap S_b|}{|S_a \cup S_b|}
  $$
- If Jaccard stability $< 0.60$, the selection process is overfitting sample noise or struggling with collinearity.

---

## 7.8 Comprehensive Comparison Table of 9 Selection Strategies

```
+----------------------------------------------------------------------------------------------------+
|                               FEATURE SELECTION STRATEGY COMPARISON                                |
+----------------------------------------------------------------------------------------------------+
| Method                  Type      Relationship Captured  Computational Cost  Handles Synergies?   |
+----------------------------------------------------------------------------------------------------+
| 1. Variance Threshold   Filter    None (Feature Spread)  O(N * P) - Fastest  No                   |
| 2. Correlation Filter   Filter    Linear Monotonic       O(N * P^2) - Fast   No                   |
| 3. Univariate F-Test    Filter    Strictly Linear        O(N * P) - Fast     No                   |
| 4. Mutual Information   Filter    Non-Linear & Complex   O(N * P * log N)    No                   |
| 5. L1 Lasso Penalty     Embedded  Linear Combinations    O(N * P * iters)    Yes                  |
| 6. Tree Impurity (MDI)  Embedded  Non-Linear Trees       O(Trees * Depth)    Yes (Biased to card) |
| 7. Permutation Import   Wrapper   True Generalization    O(P * Predict)      Yes                  |
| 8. Recursive (RFE)      Wrapper   Model-Specific         O(P * Fit)          Yes                  |
| 9. Sequential (SFS)     Wrapper   Greedy Global Search   O(P^2 * CV * Fit)   Yes (Most Exhaustive)|
+----------------------------------------------------------------------------------------------------+
```
"""
    cells.append(("markdown", md_sec7))

    # Code Cell 7: Feature Selection Benchmark & Stability Audit
    code_select_bench = """# Code Cell 07: Feature Selection Benchmark & Stability Audit
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LassoCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression, RFE, VarianceThreshold
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

# Prepare Feature Matrix for Regression (Dataset A) with known signal + noise
feature_cols = [
    'area_sqft', 'bedrooms', 'bathrooms', 'property_age', 'dist_center_km',
    'garage_cars', 'lot_frontage', 'redundant_area_m2', 'noisy_sensor_1',
    'noisy_sensor_2', 'constant_feat', 'area_per_bed', 'bed_to_bath'
]
X_sel_df = df_house[feature_cols].copy()
y_sel = df_house['sale_price'].values

# Impute median for missing features to enable selection evaluation
imputer = SimpleImputer(strategy='median')
X_sel_clean = imputer.fit_transform(X_sel_df)

print("=" * 85)
print("FEATURE SELECTION & STABILITY AUDIT (Dataset A Regression)")
print("=" * 85)
print(f"Candidate Feature Pool: {len(feature_cols)} features ({X_sel_clean.shape[1]} columns)")

# 1. Variance Threshold Audit
vt = VarianceThreshold(threshold=0.01)
vt.fit(X_sel_clean)
dropped_vt = [col for col, keep in zip(feature_cols, vt.get_support()) if not keep]
print(f"1. Variance Threshold (threshold=0.01): Dropped {len(dropped_vt)} invariant feature(s): {dropped_vt}")
print("-" * 85)

# 2. Linear F-Test vs. Mutual Information Ranking
f_scores, _ = f_regression(X_sel_clean, y_sel)
mi_scores = mutual_info_regression(X_sel_clean, y_sel, random_state=GLOBAL_SEED)

df_rankings = pd.DataFrame({
    'Feature': feature_cols,
    'F-Score': np.round(f_scores, 2),
    'Mutual Info': np.round(mi_scores, 4)
}).sort_values(by='Mutual Info', ascending=False).reset_index(drop=True)

print("2. Univariate Ranking Comparison (Top 7 Features by Mutual Information):")
print(df_rankings.head(7).to_string(index=False))
print("-" * 85)

# 3. Model-Based Selection via L1 Lasso Shrinkage
lasso = LassoCV(cv=5, random_state=GLOBAL_SEED, max_iter=2000)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_sel_clean)
lasso.fit(X_scaled, y_sel)

lasso_selected = [col for col, coef in zip(feature_cols, lasso.coef_) if abs(coef) > 1e-4]
print(f"3. L1 Lasso Shrinkage: Selected {len(lasso_selected)}/{len(feature_cols)} features.")
print(f"   Zeroed-out uninformative features: {[col for col in feature_cols if col not in lasso_selected]}")
print("-" * 85)

# 4. Feature Selection Stability Analysis Across 5 Folds (RFE with Ridge)
kf_stab = KFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)
selected_subsets = []

for fold, (tr_idx, val_idx) in enumerate(kf_stab.split(X_scaled, y_sel)):
    rfe = RFE(estimator=Ridge(alpha=1.0), n_features_to_select=6)
    rfe.fit(X_scaled[tr_idx], y_sel[tr_idx])
    selected_subsets.append(set(np.array(feature_cols)[rfe.support_]))

# Calculate Pairwise Jaccard Stability
jaccard_scores = []
for i in range(len(selected_subsets)):
    for j in range(i + 1, len(selected_subsets)):
        intersection = len(selected_subsets[i] & selected_subsets[j])
        union = len(selected_subsets[i] | selected_subsets[j])
        jaccard_scores.append(intersection / union)

mean_jaccard = np.mean(jaccard_scores)
print("4. Feature Selection Stability Across Cross-Validation Folds:")
print(f"   Mean Pairwise Jaccard Stability Index: {mean_jaccard:.4f} (Robust Stability > 0.85)")
print(f"   Consistently Selected Core Features: {list(set.intersection(*selected_subsets))}")
print("=" * 85)
"""
    cells.append(("code", code_select_bench))

    return cells
