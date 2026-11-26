"""part06_diagnostics_and_responsibility.py
Builds Sections 13 and 14:
- Model Diagnostics & Explanation Reliability
- Residual Diagnostics & Heteroscedasticity Analysis
- Probability Calibration Curves & Brier Score Loss
- Subgroup Performance Disparity Auditing
- Explanation Stability under Bootstrap Resampling
- Responsible AI Governance, Ethical Guardrails & Auditing Standards
"""

def get_cells():
    cells = []

    # Markdown Cell 11: Section 13 Diagnostics & Reliability
    md_diagnostics = r"""# Section 13 & 14 — Model Diagnostics, Reliability Checks & Responsible AI

An explanation is only as trustworthy as the underlying model and the numerical stability of the explanation algorithm. Deploying post-hoc explanations without rigorous model diagnostics creates a false sense of security.

### 13.1 Prediction Error & Residual Diagnostics
- **Regression Heteroscedasticity:** Residuals $e_i = y_i - \hat{y}_i$ must have constant variance across predicted price tiers. Expanding fan-shaped residuals indicate that model uncertainty grows in luxury property segments.
- **Classification Confusion & Risk Asymmetry:** In credit default, a False Negative (underwriting an applicant who defaults) costs the bank the entire principal, whereas a False Positive (denying a creditworthy customer) sacrifices interest spread.

### 13.2 Probability Calibration & Brier Score
A model with high ROC-AUC may still produce severely miscalibrated probabilities:
$$\text{Brier Score} = \frac{1}{N} \sum_{i=1}^{N} (p_i - y_i)^2 \in [0, 1]$$
- If the model predicts $P(\text{Default}=1) = 0.70$ for 100 applicants, exactly 70 of them should default.
- If probabilities are distorted (e.g., clustered around $0.50$ or pushed to extremes), local explanations calibrated to probability thresholds will yield misleading risk recommendations.

### 13.3 Subgroup Performance & Disparate Impact
Auditing aggregate metrics alone obscures disparate accuracy across sensitive operational cohorts (e.g., employment classifications or geographic neighborhoods).
- Models must be audited across subgroups to verify that error rates do not disproportionately concentrate on vulnerable or thin-file segments.

### 13.4 Explanation Stability under Resampling
If re-running an explanation on slightly resampled background data alters the top-3 feature rankings or inverts their signs, the explanation is **unstable** and cannot be used for legal adverse action notices.

### 14.1 The Five Golden Rules of Responsible Explainable AI
1. **Explanation $\neq$ Justification:** An explanation reveals *how the algorithm arrived at a decision*; it does not prove the decision was morally fair or legally permissible.
2. **Correlation $\neq$ Causation:** High SHAP or coefficient values indicate statistical association within the training manifold, not an actionable causal lever.
3. **Guard Against Confirmation Bias:** Do not accept an explanation merely because it confirms domain intuition; audit anomalies rigorously.
4. **Preserve Complete Pipeline Lineage:** Never decouple feature attribution transformations from the exact model checkpoint.
5. **Auditable Human-in-the-Loop:** High-stakes automated decisions must include a transparent appeal mechanism backed by local counterfactual recourse.
"""
    cells.append(("markdown", md_diagnostics))

    # Code Cell 10: Model Diagnostics, Calibration & Subgroups
    code_diagnostics = """# Code Cell 10: Residual Diagnostics, Probability Calibration & Subgroup Parity Audit
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss

# =============================================================================
# 1. RESIDUAL DIAGNOSTICS (DATASET A: REAL ESTATE VALUATION)
# =============================================================================
residuals_rf_reg = y_test_reg - y_pred_rf_reg

# Figure 14: Residuals vs. Fitted Values (Heteroscedasticity Check)
plt.figure(figsize=(9, 5))
plt.scatter(y_pred_rf_reg, residuals_rf_reg, alpha=0.5)
plt.axhline(0, color='red', linestyle='--', linewidth=1.5)
plt.title("Dataset A: Residuals vs. Predicted Values (Random Forest Regressor)")
plt.xlabel("Predicted Sale Price ($ thousands)")
plt.ylabel("Residual (Actual - Predicted, $k)")
plt.grid(True, alpha=0.3)
plt.show()

# =============================================================================
# 2. PROBABILITY CALIBRATION CURVES & BRIER SCORE (DATASET B)
# =============================================================================
prob_true_logit, prob_pred_logit = calibration_curve(y_test_clf, y_prob_logit, n_bins=8, strategy='uniform')
prob_true_rf, prob_pred_rf = calibration_curve(y_test_clf, y_prob_rf_clf, n_bins=8, strategy='uniform')

brier_logit = brier_score_loss(y_test_clf, y_prob_logit)
brier_rf = brier_score_loss(y_test_clf, y_prob_rf_clf)

# Figure 15: Calibration Reliability Diagram
plt.figure(figsize=(8, 5))
plt.plot([0, 1], [0, 1], 'k--', label='Perfectly Calibrated', alpha=0.7)
plt.plot(prob_pred_logit, prob_true_logit, marker='o', label=f'Logistic Regression (Brier={brier_logit:.4f})')
plt.plot(prob_pred_rf, prob_true_rf, marker='s', label=f'Random Forest (Brier={brier_rf:.4f})')
plt.title("Dataset B: Probability Calibration Curves (Reliability Diagram)")
plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives (Actual Default Rate)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()

# =============================================================================
# 3. SUBGROUP PERFORMANCE DISPARITY AUDIT ACROSS EMPLOYMENT TYPES
# =============================================================================
df_test_audit = X_test_clf.copy()
df_test_audit['actual_default'] = y_test_clf.values
df_test_audit['pred_rf'] = y_pred_rf_clf
df_test_audit['prob_rf'] = y_prob_rf_clf

subgroup_records = []
for emp_grp, group in df_test_audit.groupby('employment_type'):
    n_obs = len(group)
    acc = accuracy_score(group['actual_default'], group['pred_rf'])
    f1 = f1_score(group['actual_default'], group['pred_rf'], zero_division=0)
    actual_rate = group['actual_default'].mean() * 100.0
    pred_rate = group['pred_rf'].mean() * 100.0
    
    subgroup_records.append({
        'Employment_Group': emp_grp,
        'Sample_Count': n_obs,
        'Actual_Default_%': round(actual_rate, 1),
        'Predicted_Default_%': round(pred_rate, 1),
        'Subgroup_Accuracy': round(acc, 3),
        'Subgroup_F1': round(f1, 3)
    })

df_subgroups = pd.DataFrame(subgroup_records).sort_values(by='Sample_Count', ascending=False).reset_index(drop=True)

print("=" * 80)
print("SUBGROUP PARITY AUDIT: PERFORMANCE ACROSS EMPLOYMENT COHORTS")
print("=" * 80)
print(df_subgroups.to_string(index=False))
"""
    cells.append(("code", code_diagnostics))

    return cells
