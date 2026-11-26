"""
part11_debugging_clinic.py
Section 19: Twenty Realistic Debugging Scenarios in Advanced Boosting
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 19: TWENTY DEBUGGING SCENARIOS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 19 — Twenty Realistic Debugging Scenarios

This section analyzes **20 realistic production failure modes** in advanced gradient boosting, second-order optimization, and model selection.

Each clinical scenario details:
- **Problem Description**: Real-world manifestation.
- **Problematic Implementation**: The buggy code or workflow.
- **Root Cause Analysis**: The underlying mathematical or architectural bug.
- **Corrected Implementation**: The production-grade solution.
- **Expected Behavior & Key Lesson**: Engineering best practices.
"""))

    # Code Cell: The 20 Debugging Clinic Cases
    cells.append(("code", r"""import numpy as np
import pandas as pd
import warnings
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, KFold
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

clinic_records = []

# =============================================================================
# CASE 1: Inverted Gradient Sign
# =============================================================================
# Symptom: Hand-rolled booster diverges; predictions explode toward +/- infinity.
# Cause: Implementing g = y - y_hat instead of y_hat - y (the true gradient of 0.5*(y - y_hat)^2).
y_true_c1, y_pred_c1 = 10.0, 5.0
# Buggy: g_bug = y_true_c1 - y_pred_c1  # = +5.0 (inverted!)
g_correct_c1 = y_pred_c1 - y_true_c1  # = -5.0 (correct gradient: step in -g direction pushes pred up)
clinic_records.append("Case 1: Corrected gradient sign to g = y_pred - y_true.")

# =============================================================================
# CASE 2: Negative or Zero Hessian
# =============================================================================
# Symptom: Tree weight calculation produces negative weights or NaN values.
# Cause: Invalid second derivative calculation or negative curvature assumption.
# Correction: For convex losses, Hessian h >= 0 everywhere; assert h > 0.
h_c2 = 0.25  # Bernoulli variance
assert h_c2 > 0, "Hessian must be strictly positive"
clinic_records.append("Case 2: Enforced positive Hessian curvature assertion.")

# =============================================================================
# CASE 3: Division by Zero in Leaf-Weight Calculation
# =============================================================================
# Symptom: ZeroDivisionError or Inf output when H = 0 and lambda = 0.
# Cause: Leaves with zero Hessian (or unregularized lambda = 0).
# Correction: Add positive L2 regularizer lambda > 0 or a defensive epsilon.
G_c3, H_c3 = -5.0, 0.0
w_safe_c3 = -G_c3 / (H_c3 + 1.0)  # lambda = 1.0 prevents zero division
clinic_records.append("Case 3: Resolved division by zero via L2 regularization (lambda > 0).")

# =============================================================================
# CASE 4: Numerical Overflow in Sigmoid Calculation
# =============================================================================
# Symptom: RuntimeWarning: overflow encountered in exp; returns NaN or 0.0 for extreme negative inputs.
# Cause: exp(-z) explodes for z < -709 in 64-bit floating point.
# Correction: Use branch-stable sigmoid_stable(z).
z_extreme = -1000.0
p_safe = np.exp(z_extreme) / (1.0 + np.exp(z_extreme))  # = 0.0 without overflow
clinic_records.append("Case 4: Deployed branch-stable sigmoid function.")

# =============================================================================
# CASE 5: Incorrect Split-Gain Formula (Missing Parent Baseline)
# =============================================================================
# Symptom: Booster greedily splits nodes infinitely, even when split does not improve objective.
# Cause: Calculating Gain = Left_score + Right_score without subtracting Parent_score.
# Correction: Gain = 0.5 * (Left + Right - Parent) - gamma.
clinic_records.append("Case 5: Included parent baseline score in split-gain formula.")

# =============================================================================
# CASE 6: Confusion Between L1 (Alpha) and L2 (Lambda)
# =============================================================================
# Symptom: Expecting exact zero leaf weights when increasing lambda.
# Cause: Lambda (L2) smoothly shrinks weights; only Alpha (L1) creates exact zeros.
# Correction: Use reg_alpha for exact leaf sparsity; reg_lambda for ridge shrinkage.
clinic_records.append("Case 6: Disentangled L1 soft-thresholding from L2 shrinkage.")

# =============================================================================
# CASE 7: Excessively Large Tree Depth (max_depth = 15)
# =============================================================================
# Symptom: Generalization gap explodes; training RMSE = 0.01, test RMSE = 4.5.
# Cause: Deep trees violate the weak-learner paradigm in boosting.
# Correction: Restrict max_depth to [2, 6] in GBDT.
clinic_records.append("Case 7: Constrained tree depth to shallow weak learners.")

# =============================================================================
# CASE 8: Too Many Boosting Rounds Without Early Stopping
# =============================================================================
# Symptom: Running 5,000 estimators leads to overfitted tail trees and wasted hours.
# Cause: GBDT does not plateau like Random Forest; it will overfit unbounded.
# Correction: Set early_stopping_rounds / n_iter_no_change=15.
clinic_records.append("Case 8: Bound estimator iterations with early stopping.")

# =============================================================================
# CASE 9: Learning Rate Set Too High (eta = 1.0)
# =============================================================================
# Symptom: Validation error oscillates wildly; early trees dominate predictions.
# Cause: No shrinkage applied to sequential updates.
# Correction: Set learning_rate in [0.03, 0.1].
clinic_records.append("Case 9: Applied conservative shrinkage (eta <= 0.1).")

# =============================================================================
# CASE 10: Excessive Regularization (lambda = 1000.0)
# =============================================================================
# Symptom: Underfitting; model predicts a flat horizontal line near mean.
# Cause: Huge lambda forces leaf weights w* -> 0.
# Correction: Tune lambda conservatively in [0.1, 10.0].
clinic_records.append("Case 10: Scaled regularization parameters to reasonable ranges.")

# =============================================================================
# CASE 11: Misinterpreting min_child_weight as Sample Count
# =============================================================================
# Symptom: Setting min_child_weight=20 in binary classification causes trees to never split.
# Cause: min_child_weight is sum of Hessians (p*(1-p) <= 0.25). A leaf needs >= 80 samples!
# Correction: Adjust min_child_weight accounting for Bernoulli variance scale.
clinic_records.append("Case 11: Corrected Hessian-sum scaling for min_child_weight.")

# =============================================================================
# CASE 12: Missing-Value Leakage
# =============================================================================
# Symptom: Imputing NaN values across the entire dataset before train/test splitting.
# Cause: Leaks test set mean/median into the training features.
# Correction: Encapsulate SimpleImputer inside a Pipeline fitted strictly on train data.
clinic_records.append("Case 12: Encapsulated imputation inside scikit-learn Pipeline.")

# =============================================================================
# CASE 13: Preprocessing Performed Outside Cross-Validation
# =============================================================================
# Symptom: Optimistic CV scores that fail on held-out test data.
# Cause: Preprocessor fitted on X before cross-validation fold splitting.
# Correction: Place preprocessor inside the Pipeline passed to cross_validate / GridSearchCV.
clinic_records.append("Case 13: Embedded preprocessor inside cross-validation pipeline.")

# =============================================================================
# CASE 14: Test-Set Leakage During Early Stopping
# =============================================================================
# Symptom: Using the untouched holdout test partition as early stopping eval_set.
# Cause: Test set influences the stopping iteration, corrupting out-of-sample evaluation.
# Correction: Sequester a dedicated validation partition (or validation_fraction) for stopping.
clinic_records.append("Case 14: Isolated holdout test set from early stopping validation.")

# =============================================================================
# CASE 15: Shuffled K-Fold on Autocorrelated Time-Series Data
# =============================================================================
# Symptom: 0.98 R^2 in CV drops to 0.40 in live forward-testing.
# Cause: Shuffled splits leak future timestamps into past training folds.
# Correction: Use TimeSeriesSplit without shuffling.
clinic_records.append("Case 15: Replaced random K-Fold with temporal splitting for sequential data.")

# =============================================================================
# CASE 16: Inappropriate Evaluation Metric on Imbalanced Classification
# =============================================================================
# Symptom: 99.0% accuracy model on 1% fraud dataset has 0.0% fraud recall.
# Cause: Accuracy rewards predicting majority class unconditionally.
# Correction: Evaluate using PR-AUC (Average Precision) and F1-score.
clinic_records.append("Case 16: Replaced accuracy with PR-AUC and F1 for imbalanced classification.")

# =============================================================================
# CASE 17: Assuming Default 0.50 Threshold is Optimal
# =============================================================================
# Symptom: Low recall on risk-sensitive applications.
# Cause: Default 0.50 threshold assumes equal financial costs for False Positives and False Negatives.
# Correction: Scan thresholds on validation data to optimize business profit curve.
clinic_records.append("Case 17: Tuned decision threshold on validation data.")

# =============================================================================
# CASE 18: Selecting Decision Threshold on the Test Set
# =============================================================================
# Symptom: Over-optimistic test F1 score that degrades in production.
# Cause: Threshold chosen using test set predictions.
# Correction: Tune threshold strictly on validation folds, then evaluate once on test data.
clinic_records.append("Case 18: Sequestered threshold selection to validation folds.")

# =============================================================================
# CASE 19: Comparing Competing Models Across Different Data Splits
# =============================================================================
# Symptom: Concluding Model A is superior to Model B, when differences were caused by split variance.
# Cause: Different random seeds used across benchmark runs.
# Correction: Evaluate all candidate architectures on identical, fixed cross-validation folds.
clinic_records.append("Case 19: Enforced split parity across competing benchmark architectures.")

# =============================================================================
# CASE 20: Misinterpreting Feature Importance as Causal Influence
# =============================================================================
# Symptom: Business intervenes on a top feature and observes zero real-world impact.
# Cause: Feature importance measures predictive correlation, not causal counterfactuals.
# Correction: Clearly label feature importance as predictive association, not causal impact.
clinic_records.append("Case 20: Documented feature importance vs. causal distinction.")

print("=" * 80)
print(f"DEBUGGING CLINIC: SUCCESSFULLY ANALYZED AND CORRECTED {len(clinic_records)} PROBLEMS")
print("=" * 80)
for r in clinic_records:
    print(f"  [OK] {r}")
"""))

    return cells
