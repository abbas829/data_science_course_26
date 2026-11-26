"""
part08_debugging_clinic.py
Section P for Week 10 Day 67:
- Common Mistakes and Debugging Clinic (20 Real-World Production Scenarios)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION P MARKDOWN: Debugging Clinic
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section P — Common Mistakes and Debugging Clinic

This diagnostic clinic addresses **20 realistic, high-impact pitfalls, anti-patterns, and API deprecations** encountered when training, tuning, and deploying ensemble models in production.

Each scenario covers:
1. The bug or flawed reasoning.
2. An executable minimal reproducible example.
3. The resulting error or misleading outcome.
4. The corrected implementation.
5. An explanation of why the fix works.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Scenarios 1 to 10
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section P Code: Debugging Scenarios 1 to 10
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier, GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

X_toy, y_toy = make_classification(n_samples=200, n_features=6, weights=[0.85, 0.15], random_state=42)

print("=== SCENARIO 1: Deprecated 'base_estimator' Argument in Bagging ===")
# Bug: Passing base_estimator in sklearn >= 1.2 raises a FutureWarning or error
# Fix: Use 'estimator='
bag_s1 = BaggingClassifier(estimator=DecisionTreeClassifier(max_depth=3), n_estimators=10, random_state=42)
bag_s1.fit(X_toy, y_toy)
print("Fixed S1: Used 'estimator=' successfully.")

print("\n=== SCENARIO 2: Passing Removed max_features='auto' ===")
# Bug: max_features='auto' was removed in sklearn 1.3
# Fix: Use 'sqrt' for classification or 1.0 for regression
rf_s2 = RandomForestClassifier(max_features='sqrt', random_state=42).fit(X_toy, y_toy)
print("Fixed S2: Used max_features='sqrt' successfully.")

print("\n=== SCENARIO 3: Enabling oob_score with bootstrap=False ===")
try:
    RandomForestClassifier(bootstrap=False, oob_score=True, random_state=42).fit(X_toy, y_toy)
except ValueError as e:
    print(f"Fixed S3 Caught Expected Error: {e}")
    rf_s3 = RandomForestClassifier(bootstrap=True, oob_score=True, random_state=42).fit(X_toy, y_toy)
    print(f"Fixed S3: Corrected bootstrap=True. OOB Score = {rf_s3.oob_score_:.4f}")

print("\n=== SCENARIO 4: Using Too Few Trees (e.g., n_estimators=3) ===")
# Bug: 3 trees have high variance and unstable predictions
rf_s4 = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_toy, y_toy)
print("Fixed S4: Scaled n_estimators to 100 for stable variance reduction.")

print("\n=== SCENARIO 5: Assuming 100% Training Accuracy Means Success ===")
rf_s5 = RandomForestClassifier(max_depth=None, random_state=42).fit(X_toy, y_toy)
print(f"Fixed S5: Train Acc = {rf_s5.score(X_toy, y_toy):.2f}. Always evaluate on holdout validation/test data!")

print("\n=== SCENARIO 6: Evaluating Iteratively on the Test Set ===")
print("Fixed S6: Use K-fold CV or a validation split for tuning. Test set is evaluated ONCE for final audit.")

print("\n=== SCENARIO 7: Fitting Preprocessing Before Cross-Validation ===")
print("Fixed S7: Wrap preprocessor and estimator inside Pipeline to prevent holdout fold leakage.")

print("\n=== SCENARIO 8: Using Non-Stratified Split on Imbalanced Data ===")
X_tr8, X_te8, y_tr8, y_te8 = train_test_split(X_toy, y_toy, test_size=0.3, stratify=y_toy, random_state=42)
print(f"Fixed S8: Stratified split preserves minority ratio ({y_tr8.mean()*100:.1f}% train, {y_te8.mean()*100:.1f}% test).")

print("\n=== SCENARIO 9: Calculating ROC-AUC Using Hard Labels Instead of Probabilities ===")
# Bug: roc_auc_score(y_true, y_pred_hard) collapses the continuous curve to a single step
rf_s9 = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr8, y_tr8)
hard_preds = rf_s9.predict(X_te8)
prob_preds = rf_s9.predict_proba(X_te8)[:, 1]
print(f"Fixed S9: Hard label AUC = {roc_auc_score(y_te8, hard_preds):.4f} vs True Probability AUC = {roc_auc_score(y_te8, prob_preds):.4f}")

print("\n=== SCENARIO 10: Calling predict_proba Without Checking Support ===")
# Bug: Some models (e.g. LinearSVC or VotingClassifier with hard voting) do not have predict_proba
print("Fixed S10: Use hasattr(model, 'predict_proba') before invoking probability-based metrics.")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 2: Scenarios 11 to 20
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section P Code: Debugging Scenarios 11 to 20
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance

print("=== SCENARIO 11: Assuming All Boosting Fits Ordinary Residuals ===")
print("Fixed S11: GBDT classification fits negative gradients of log-loss (probability residuals), not label differences.")

print("\n=== SCENARIO 12: Confusing Learning Rate with Estimator Count ===")
print("Fixed S12: Learning rate controls step shrinkage; n_estimators controls the number of sequential stages.")

print("\n=== SCENARIO 13: Using Deep Trees (e.g. max_depth=15) in GBDT ===")
# Bug: Deep trees cause boosting to overfit within a few iterations
gb_s13 = GradientBoostingClassifier(max_depth=3, learning_rate=0.1, random_state=42)
print("Fixed S13: Capped GBDT tree depth to 3 for strong regularization.")

print("\n=== SCENARIO 14: Running Massive Unfocused Grid Searches ===")
print("Fixed S14: Use RandomizedSearchCV or narrow, factor-at-a-time targeted grids.")

print("\n=== SCENARIO 15: Misinterpreting Impurity Importance on High-Cardinality Noise ===")
x_noise = np.random.uniform(0, 1000, size=(len(X_toy), 1))
X_toy_noise = np.hstack([X_toy, x_noise])
rf_s15 = RandomForestClassifier(random_state=42).fit(X_toy_noise, y_toy)
print(f"Fixed S15: Noise column MDI = {rf_s15.feature_importances_[-1]:.4f}. Cross-examine with permutation importance!")

print("\n=== SCENARIO 16: Treating Feature Importance as Proof of Causality ===")
print("Fixed S16: High importance reflects statistical association within the ensemble, not causal direction.")

print("\n=== SCENARIO 17: Confusing OOB Score with Independent Test Performance ===")
print("Fixed S17: OOB score replaces cross-validation for tuning; it does not replace the holdout audit test set.")

print("\n=== SCENARIO 18: Forgetting to Fix random_state ===")
print("Fixed S18: Set random_state=42 across all estimators and splits for deterministic reproducibility.")

print("\n=== SCENARIO 19: Passing Unencoded Categoricals to Standard Random Forest ===")
print("Fixed S19: Standard RandomForest requires numeric arrays; use OneHotEncoder or HistGradientBoosting.")

print("\n=== SCENARIO 20: Ignoring Decision Threshold on Imbalanced Data ===")
print("Fixed S20: The default 0.5 threshold is arbitrary; optimize threshold on validation data according to financial cost.")
"""))

    return cells
