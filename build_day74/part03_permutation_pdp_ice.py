"""part03_permutation_pdp_ice.py
Builds Sections 6, 7, and 8:
- Permutation Feature Importance (PFI) with Variance Estimates
- Impact of Collinearity on PFI vs MDI
- Partial Dependence Plots (PDP) 1-Way and 2-Way Interactions
- Individual Conditional Expectation (ICE) Curves & Heterogeneity Detection
- PDP vs ICE Comparative Evaluation
"""

def get_cells():
    cells = []

    # Markdown Cell 6: Section 6 Permutation Importance
    md_pfi = r"""# Section 6 — Permutation Feature Importance (PFI) & Collinearity Dynamics

### 6.1 Mathematical Formulation of Permutation Importance
Unlike in-sample MDI, **Permutation Feature Importance (PFI)** is a model-agnostic, out-of-sample evaluation technique. Let:
- $f$ be the fitted estimator.
- $\mathcal{D}_{\text{val}} = \{(x_i, y_i)\}_{i=1}^{N_{\text{val}}}$ be a held-out validation dataset.
- $\mathcal{S}(f, \mathcal{D})$ be the evaluation metric (e.g., $R^2$, negative RMSE, or ROC-AUC).

1. Compute baseline performance: $S_{\text{base}} = \mathcal{S}(f, \mathcal{D}_{\text{val}})$.
2. For each feature $j \in \{1, \dots, p\}$:
   - Construct a corrupted dataset $\widetilde{\mathcal{D}}^{(j)}$ by randomly shuffling feature column $j$, destroying its relationship with target $y$ while preserving its marginal empirical distribution.
   - Compute the degraded performance: $S_{\text{perm}}^{(j)} = \mathcal{S}(f, \widetilde{\mathcal{D}}^{(j)})$.
   - The permutation importance is the drop in metric:
     $$I_j = S_{\text{base}} - S_{\text{perm}}^{(j)}$$
3. Repeat the permutation $K$ times (e.g., $K=10$) to compute both empirical mean $\bar{I}_j$ and standard error $\sigma(I_j) / \sqrt{K}$.

### 6.2 The Collinearity Masking Effect
When two features $x_1$ and $x_2$ share strong collinearity ($\rho \ge 0.85$):
- When feature $x_1$ is shuffled, the model can still recover the shared underlying signal directly from $x_2$.
- Consequently, $S_{\text{perm}}^{(1)}$ experiences only a mild decline, and $I_1$ appears misleadingly low.
- When $x_2$ is shuffled individually, $I_2$ likewise appears low.
- **Rule of Thumb:** Permutation importance reflects *marginal unique information*, not total systemic importance. Always inspect correlation matrices alongside PFI scores.
"""
    cells.append(("markdown", md_pfi))

    # Code Cell 5: Permutation Importance
    code_pfi = """# Code Cell 05: Out-of-Sample Permutation Feature Importance Evaluation
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance

# =============================================================================
# 1. COMPUTE PERMUTATION IMPORTANCE ON HELD-OUT VALIDATION SET
# =============================================================================
# Dataset A: Regression Pipeline (R2 Scorer)
pfi_reg = permutation_importance(
    pipe_rf_reg, X_test_reg, y_test_reg,
    scoring='r2', n_repeats=5, random_state=GLOBAL_SEED, n_jobs=-1
)

df_pfi_reg = pd.DataFrame({
    'Feature': X_test_reg.columns,
    'Mean_Importance_Drop_R2': pfi_reg.importances_mean,
    'Std_Dev': pfi_reg.importances_std
}).sort_values(by='Mean_Importance_Drop_R2', ascending=False).reset_index(drop=True)

# Dataset B: Classification Pipeline (ROC-AUC Scorer)
pfi_clf = permutation_importance(
    pipe_rf_clf, X_test_clf, y_test_clf,
    scoring='roc_auc', n_repeats=5, random_state=GLOBAL_SEED, n_jobs=-1
)

df_pfi_clf = pd.DataFrame({
    'Feature': X_test_clf.columns,
    'Mean_Importance_Drop_AUC': pfi_clf.importances_mean,
    'Std_Dev': pfi_clf.importances_std
}).sort_values(by='Mean_Importance_Drop_AUC', ascending=False).reset_index(drop=True)

print("=" * 80)
print("DATASET A: OUT-OF-SAMPLE PERMUTATION IMPORTANCE (R2 DROP ON TEST SET)")
print("=" * 80)
print(df_pfi_reg.to_string(index=False))

print("\\n" + "=" * 80)
print("DATASET B: OUT-OF-SAMPLE PERMUTATION IMPORTANCE (ROC-AUC DROP ON TEST SET)")
print("=" * 80)
print(df_pfi_clf.to_string(index=False))

# Figure 5: Permutation Importance with Error Bars (Dataset A)
plt.figure(figsize=(9, 5))
plt.barh(df_pfi_reg['Feature'][:7], df_pfi_reg['Mean_Importance_Drop_R2'][:7], 
         xerr=df_pfi_reg['Std_Dev'][:7], capsize=4)
plt.gca().invert_yaxis()
plt.title("Dataset A: Permutation Feature Importance (Mean R2 Loss +/- 1 SD)")
plt.xlabel("Drop in Test Set R2")
plt.grid(True, alpha=0.3)
plt.show()

# Figure 6: Permutation Importance with Error Bars (Dataset B)
plt.figure(figsize=(9, 5))
plt.barh(df_pfi_clf['Feature'][:7], df_pfi_clf['Mean_Importance_Drop_AUC'][:7], 
         xerr=df_pfi_clf['Std_Dev'][:7], capsize=4)
plt.gca().invert_yaxis()
plt.title("Dataset B: Permutation Feature Importance (Mean ROC-AUC Loss +/- 1 SD)")
plt.xlabel("Drop in Test Set ROC-AUC")
plt.grid(True, alpha=0.3)
plt.show()
"""
    cells.append(("code", code_pfi))

    # Markdown Cell 7: Section 7 & 8 PDP and ICE
    md_pdp_ice = r"""# Section 7 & 8 — Partial Dependence Plots (PDP) and Individual Conditional Expectation (ICE)

While feature importance establishes *which* features drive predictions, it provides zero insight into functional form: Does increasing income reduce default probability linearly, exponentially, or with a sharp threshold saturation?

### 7.1 Partial Dependence Plots (PDP)
Partial dependence marginalizes the model output over the empirical distribution of all unobserved features $X_{-j}$:
$$PD_j(x_j) = \mathbb{E}_{X_{-j}}[f(x_j, X_{-j})] \approx \frac{1}{N} \sum_{i=1}^{N} f\left(x_j, x_{-j}^{(i)}\right)$$
- **One-Way PDP:** Evaluates how the population-average prediction evolves across a discrete evaluation grid for a single feature $x_j$.
- **Two-Way PDP:** Evaluates joint response surfaces across pairs of features $(x_j, x_k)$, uncovering non-linear interaction landscapes.
- **Fundamental Extrapolation Risk:** When features are correlated (e.g., $X_{\text{bedrooms}} = 5$ paired with $X_{\text{area}} = 900\text{ sqft}$), PDP forces the model to evaluate synthetic points outside the true data manifold.

### 8.1 Individual Conditional Expectation (ICE)
Aggregate PDP curves can create severe optical illusions when interaction effects are present. If a feature affects half the population positively and the other half negatively, the average partial dependence curve is flat ($PD_j(x) \approx 0$).

**ICE curves** solve this by plotting the instance-level response function for each observation $i$:
$$f_i(x_j) = f\left(x_j, x_{-j}^{(i)}\right)$$

| Dimension | Partial Dependence (PDP) | Individual Conditional Expectation (ICE) |
| :--- | :--- | :--- |
| **Output Representation** | Single aggregate expected response curve | Multiple individual observation trajectories |
| **Heterogeneity Detection** | Completely masked by population averaging | Visually revealed through diverging curve slopes |
| **Interaction Diagnosis** | Requires explicit 2-way joint grid evaluation | Visible in 1-way plots when curves cross or fan out |
| **Computational Footprint** | $O(G \cdot N)$ predictions ($G$ grid points) | $O(G \cdot N)$ predictions (identical computation, richer display) |
"""
    cells.append(("markdown", md_pdp_ice))

    # Code Cell 6: PDP & ICE Demonstrations
    code_pdp_ice = """# Code Cell 06: Partial Dependence (PDP) & Individual Conditional Expectation (ICE) Displays
import numpy as np
import matplotlib.pyplot as plt
from sklearn.inspection import PartialDependenceDisplay

# =============================================================================
# 1. 1-WAY PDP WITH ICE OVERLAY (DATASET A: LIVING AREA & PROPERTY AGE)
# =============================================================================
# Figure 7: PDP + ICE for Living Area (Random Forest Regressor)
fig, ax = plt.subplots(figsize=(9, 5))
PartialDependenceDisplay.from_estimator(
    pipe_rf_reg, X_test_reg.iloc[:50], 
    features=['living_area_sqft'],
    kind='both', # Shows both ICE curves (thin lines) and PDP (thick line)
    ax=ax,
    grid_resolution=25
)
plt.title("Dataset A: PDP (Average) & ICE (Individual) for Living Area (sqft)")
plt.xlabel("Living Area (sqft)")
plt.ylabel("Predicted Sale Price ($k)")
plt.grid(True, alpha=0.3)
plt.show()

# Figure 8: 1-Way PDP for Dataset B Credit Default (Credit Utilization & DTI)
fig, ax = plt.subplots(figsize=(9, 5))
PartialDependenceDisplay.from_estimator(
    pipe_rf_clf, X_test_clf.iloc[:100],
    features=['credit_utilization_ratio'],
    kind='average',
    response_method='predict_proba', # Explain probability of default
    ax=ax,
    grid_resolution=25
)
plt.title("Dataset B: Partial Dependence of Default Probability on Credit Utilization")
plt.xlabel("Credit Utilization Ratio")
plt.ylabel("Expected Default Probability P(Default=1)")
plt.grid(True, alpha=0.3)
plt.show()

# Figure 9: 2-Way Partial Dependence Interaction Surface
fig, ax = plt.subplots(figsize=(9, 6))
PartialDependenceDisplay.from_estimator(
    pipe_rf_clf, X_test_clf.iloc[:100],
    features=[('debt_to_income_ratio', 'credit_utilization_ratio')],
    kind='average',
    response_method='predict_proba',
    ax=ax,
    grid_resolution=15
)
plt.title("Dataset B: 2-Way Partial Dependence Surface (DTI vs. Credit Utilization)")
plt.xlabel("Debt-to-Income Ratio")
plt.ylabel("Credit Utilization Ratio")
plt.show()
"""
    cells.append(("code", code_pdp_ice))

    return cells
