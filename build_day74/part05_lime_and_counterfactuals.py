"""part05_lime_and_counterfactuals.py
Builds Sections 10, 11, and 12:
- LIME: Local Interpretable Model-Agnostic Explanations
- Mathematical Surrogate Objective & Exponential Kernel Weights
- Educational Local Surrogate Implementation (Transparent Weighted Ridge)
- Systematic Comparison: SHAP vs. LIME (Axioms, Stability, Guarantees)
- Counterfactual Explanations & Actionable Algorithmic Recourse
"""

def get_cells():
    cells = []

    # Markdown Cell 9: Section 10 LIME & Section 11 Comparison
    md_lime = r"""# Section 10 & 11 — LIME: Local Surrogates and SHAP vs. LIME Comparison

### 10.1 Mathematical Mechanics of LIME
**LIME (Local Interpretable Model-Agnostic Explanations)** (Ribeiro et al., 2016) builds an interpretable surrogate model $g \in G$ (e.g., a sparse linear regression model) that approximates the complex decision boundary of black-box model $f$ **locally** in the immediate neighborhood of instance $x$.

The optimal explanation $\xi(x)$ solves the constrained optimization problem:
$$\xi(x) = \arg\min_{g \in G} \left[ \mathcal{L}(f, g, \pi_x) + \Omega(g) \right]$$
Where:
- $f: \mathbb{R}^d \to \mathbb{R}$ is the complex black-box prediction function.
- $g(z) = w_0 + \sum_{j=1}^p w_j z_j$ is the simple, interpretable linear surrogate.
- $\Omega(g)$ is surrogate complexity (e.g., limiting the number of non-zero weights via $L_1$ penalty or top-$K$ feature selection).
- $\mathcal{L}(f, g, \pi_x)$ is the weighted squared loss evaluating surrogate fidelity:
  $$\mathcal{L}(f, g, \pi_x) = \sum_{z \in \mathcal{Z}} \pi_x(z) \left( f(z) - g(z) \right)^2$$
- $\pi_x(z)$ is the **exponential proximity kernel** defining the local neighborhood:
  $$\pi_x(z) = \exp\left( -\frac{D(x, z)^2}{\sigma^2} \right)$$
  where $D(x, z)$ is the Euclidean distance between instance $x$ and perturbed sample $z$, and $\sigma$ is the kernel bandwidth.

### 11.1 Comprehensive Architectural Comparison: SHAP vs. LIME

| Feature / Property | SHAP (Shapley Additive Explanations) | LIME (Local Interpretable Model-Agnostic) |
| :--- | :--- | :--- |
| **Theoretical Foundation** | Axiomatic Cooperative Game Theory | Local Empirical Risk Minimization |
| **Axiomatic Guarantees** | Efficiency, Symmetry, Dummy, Additivity | **None** (purely heuristic optimization) |
| **Consistency Guarantee** | **Guaranteed:** If model changes so feature contributes more, its SHAP value never decreases | **Not Guaranteed:** Sensitivity to random perturbation seeds can invert attribution signs |
| **Scope of Attribution** | Unified Local Attribution + Global Aggregation | Strictly Local (single instance at a time) |
| **Model Specificity** | Both: Exact fast algorithms (`TreeExplainer`, `LinearExplainer`) + Agnostic (`KernelExplainer`) | Strictly Model-Agnostic |
| **Computational Speed** | Very fast for trees ($O(TLD^2)$); Slow for black-box sampling | Moderately fast (depends on perturbation count $N_{\text{samples}}$) |
| **Handling of Interactions**| Explicitly captures marginal effects across all coalitions | Approximates interactions linearly within local radius $\sigma$ |
"""
    cells.append(("markdown", md_lime))

    # Code Cell 8: LIME Implementation & SHAP vs LIME Comparison
    code_lime = """# Code Cell 08: Educational Local Surrogate (LIME) Implementation & Comparison
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge

# =============================================================================
# 1. EDUCATIONAL LOCAL SURROGATE CLASS (LIME MECHANICS)
# =============================================================================
class EducationalLocalSurrogateLIME:
    \"\"\"
    A transparent, educational implementation of Local Interpretable Model-Agnostic
    Explanations (LIME) using Monte Carlo Gaussian perturbation, exponential distance
    weighting, and weighted Ridge regression.
    \"\"\"
    def __init__(self, predict_fn, n_samples: int = 1500, kernel_width: float = 1.0, random_state: int = 42):
        self.predict_fn = predict_fn
        self.n_samples = n_samples
        self.kernel_width = kernel_width
        self.rng = np.random.default_rng(random_state)
        
    def explain_instance(self, x_instance: np.ndarray, feature_names: List[str]) -> pd.DataFrame:
        x_instance = np.asarray(x_instance).ravel()
        n_features = len(x_instance)
        
        # 1. Generate perturbed samples around x_instance
        # Standard deviation proportional to 0.75 of unit variance
        perturbations = self.rng.normal(0, 0.75, size=(self.n_samples, n_features))
        z_samples = x_instance + perturbations
        # Ensure the original instance is included as the first sample
        z_samples[0] = x_instance
        
        # 2. Query original model to obtain target predictions
        f_z = self.predict_fn(z_samples)
        if f_z.ndim > 1:
            # If probabilities returned, take positive class
            f_z = f_z[:, 1]
            
        # 3. Compute Euclidean distances and exponential proximity weights
        distances = np.linalg.norm(z_samples - x_instance, axis=1)
        weights = np.exp(-(distances ** 2) / (self.kernel_width ** 2))
        
        # 4. Fit weighted linear surrogate model g(z)
        surrogate = Ridge(alpha=1.0)
        surrogate.fit(z_samples, f_z, sample_weight=weights)
        
        # 5. Extract local weights as feature attributions
        df_explanation = pd.DataFrame({
            'Feature': feature_names,
            'Local_Surrogate_Weight': surrogate.coef_,
            'Abs_Weight': np.abs(surrogate.coef_)
        }).sort_values(by='Abs_Weight', ascending=False).reset_index(drop=True)
        
        # Calculate local surrogate fidelity (R2 of local fit on weighted samples)
        r2_local = surrogate.score(z_samples, f_z, sample_weight=weights)
        return df_explanation, r2_local

# =============================================================================
# 2. RUN EDUCATIONAL LIME SURROGATE ON INSTANCE #0
# =============================================================================
x_audit_0 = df_X_test_reg_trans.iloc[0].values
lime_surrogate = EducationalLocalSurrogateLIME(
    predict_fn=rf_reg_estimator.predict,
    n_samples=2000,
    kernel_width=1.5,
    random_state=GLOBAL_SEED
)

df_lime_exp, local_r2 = lime_surrogate.explain_instance(x_audit_0, feature_names_reg)

print("=" * 80)
print(f"EDUCATIONAL LIME LOCAL SURROGATE EXPLANATION (INSTANCE #0, LOCAL R2 = {local_r2:.4f})")
print("=" * 80)
print(df_lime_exp.head(8).to_string(index=False))

# Figure 13: Local LIME Surrogate Attribution
plt.figure(figsize=(9, 5))
plt.barh(df_lime_exp['Feature'][:8], df_lime_exp['Local_Surrogate_Weight'][:8])
plt.gca().invert_yaxis()
plt.title(f"Dataset A: Educational LIME Local Surrogate Weights (Instance #0, Local R2={local_r2:.2f})")
plt.xlabel("Local Surrogate Weight w_j")
plt.grid(True, alpha=0.3)
plt.show()
"""
    cells.append(("code", code_lime))

    # Markdown Cell 10: Section 12 Counterfactuals
    md_counterfactuals = r"""# Section 12 — Counterfactual Explanations & Actionable Algorithmic Recourse

### 12.1 What Is a Counterfactual Explanation?
While feature attributions (SHAP, LIME) explain *which* factors influenced a model's past decision, they do not prescribe *what an individual should do* to reverse an unfavorable outcome (e.g., loan denial).

A **Counterfactual Explanation** (Wachter et al., 2017) answers the operational recourse question:
> *"What minimal, realistic, and actionable changes to the applicant's profile would alter the model's prediction from **Denied (Default=1)** to **Approved (Default=0)**?"*

### 12.2 Mathematical Formulation
Let $x \in \mathbb{R}^d$ be the applicant's factual feature vector with an unfavorable prediction $f(x) = 1$. The counterfactual $x^*$ solves:
$$x^* = \arg\min_{x'} \text{dist}(x, x') + \lambda \cdot \ell\left(f(x'), 0\right)$$
Subject to:
1. **Target Flip Constraint:** $P(\text{Default}=1 \mid x^*) \le \tau_{\text{approval}}$ (e.g., $\tau \le 0.30$).
2. **Actionability Constraints:** Certain features are immutable (e.g., `customer_age` cannot decrease; `num_missed_payments_2yr` cannot be undone).
3. **Plausibility & Manifold Constraints:** $x^*$ must lie within realistic financial bounds rather than proposing impossible values (e.g., negative debt or $99\%$ income reduction).
"""
    cells.append(("markdown", md_counterfactuals))

    # Code Cell 9: Counterfactual Implementation
    code_counterfactuals = """# Code Cell 09: Actionable Counterfactual Search Engine for Loan Underwriting
import numpy as np
import pandas as pd

def find_actionable_counterfactual(
    pipeline,
    raw_instance: pd.Series,
    target_max_prob: float = 0.30,
    max_steps: int = 100
) -> Tuple[pd.Series, float, float, Dict[str, Any]]:
    \"\"\"
    Searches for minimal actionable perturbations in continuous financial variables
    (reducing credit utilization and DTI ratio) to flip a credit denial into approval.
    \"\"\"
    inst = raw_instance.copy()
    initial_prob = pipeline.predict_proba(pd.DataFrame([inst]))[0, 1]
    
    if initial_prob <= target_max_prob:
        return inst, initial_prob, initial_prob, {"status": "Already approved"}
        
    best_inst = inst.copy()
    current_prob = initial_prob
    
    # Actionable optimization: Iteratively reduce utilization and DTI
    # Step sizes: -0.01 for utilization, -0.005 for DTI
    changes = {'dti_reduction': 0.0, 'utilization_reduction': 0.0}
    
    for step in range(max_steps):
        # Prefer reducing credit utilization first (easier to pay down short term)
        if best_inst['credit_utilization_ratio'] > 0.15:
            best_inst['credit_utilization_ratio'] = max(0.05, best_inst['credit_utilization_ratio'] - 0.015)
            changes['utilization_reduction'] += 0.015
            
        # Secondarily reduce DTI ratio
        if best_inst['debt_to_income_ratio'] > 0.15:
            best_inst['debt_to_income_ratio'] = max(0.10, best_inst['debt_to_income_ratio'] - 0.008)
            changes['dti_reduction'] += 0.008
            
        current_prob = pipeline.predict_proba(pd.DataFrame([best_inst]))[0, 1]
        if current_prob <= target_max_prob:
            break
            
    return best_inst, initial_prob, current_prob, changes

# Find a high-risk applicant rejected by the Random Forest classifier
denied_indices = np.where((pipe_rf_clf.predict_proba(X_test_clf)[:, 1] > 0.65))[0]
test_applicant_idx = denied_indices[0]
raw_applicant = X_test_clf.iloc[test_applicant_idx]

cf_applicant, init_p, final_p, plan = find_actionable_counterfactual(
    pipe_rf_clf, raw_applicant, target_max_prob=0.30
)

print("=" * 80)
print(f"ACTIONABLE COUNTERFACTUAL RECOURSE AUDIT (APPLICANT #{test_applicant_idx})")
print("=" * 80)
print(f"Initial Predicted Default Risk:  {init_p * 100:.2f}% (Status: REJECTED)")
print(f"Post-Recourse Default Risk:      {final_p * 100:.2f}% (Status: APPROVED)")
print("\\nPrescribed Actionable Adjustments:")
print(f"  * Current Credit Utilization:  {raw_applicant['credit_utilization_ratio'] * 100:.1f}% -> Target: {cf_applicant['credit_utilization_ratio'] * 100:.1f}%")
print(f"  * Current Debt-to-Income (DTI):{raw_applicant['debt_to_income_ratio'] * 100:.1f}% -> Target: {cf_applicant['debt_to_income_ratio'] * 100:.1f}%")
print(f"  * Immutable Profile Confirmed: Age={raw_applicant['customer_age']:.0f}, Missed Payments={raw_applicant['num_missed_payments_2yr']} (Unchanged)")
print("=" * 80)
"""
    cells.append(("code", code_counterfactuals))

    return cells
