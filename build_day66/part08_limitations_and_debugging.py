"""
part08_limitations_and_debugging.py
Chapters 21, 22, and 23 for Week 10 Day 66:
- Chapter 21: Important Limitations of Decision Trees
- Chapter 22: Comparison with Other Algorithms
- Chapter 23: Debugging Laboratory (20 Real-World Production Scenarios)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 21 MARKDOWN: Limitations of Decision Trees
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# PART VI — LIMITATIONS AND ADVANCED TOPICS

# Chapter 21 — Important Limitations of Decision Trees

### 21.1 Core Structural Limitations

While decision trees provide intuitive decision logic and handle non-linear interactions effortlessly, they suffer from fundamental mathematical and structural constraints:

1. **High Structural Variance (Instability)**:
   Because split decisions are hierarchical and greedy, a tiny perturbation in the training set near the root can cascade down the entire tree, resulting in an entirely different model topology.
2. **Axis-Aligned Partitioning (Orthogonal Cuts)**:
   Decision trees cannot draw diagonal or curved hyperplanes. To approximate a simple linear boundary $X_1 + X_2 > 0$, a tree must create a jagged staircase of dozens of orthogonal splits.
3. **Inability to Extrapolate in Regression**:
   A regression tree predicts a constant value $\bar{y}_{R_m}$ within each terminal region. If an observation arrives with feature values outside the range observed during training ($x_{\text{new}} > \max(X_{\text{train}})$), the tree cannot extrapolate a trend—it simply outputs the static average of the outermost training leaf.
4. **Stepwise Predictions (Piecewise Constant)**:
   Unlike linear regression or spline models, decision trees predict discrete plateaus. In applications requiring smooth continuous derivatives (such as physics simulations, robotics, or economic pricing curves), decision trees produce abrupt discontinuous jumps.
5. **Feature Importance Instability & Cardinality Bias**:
   Impurity-based feature importance (MDI) is heavily biased toward continuous predictors with many unique cutpoints, penalizing binary predictors with strong causal influence.
6. **Greedy Split Myopia**:
   CART looks only one step ahead. It cannot plan multi-step feature splits that jointly solve complex structures (e.g. parity or XOR problems).
7. **Loss of Interpretability with Depth**:
   Deep trees ($> 6$ levels) produce hundreds of interacting branches, destroying the white-box transparency that makes shallow trees attractive.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Demonstrating the Extrapolation Failure of Regression Trees
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 21 Code: Demonstrating the Extrapolation Failure of Regression Trees
import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import LinearRegression

# Generate linear training data in range [0, 10]
rng = np.random.default_rng(42)
x_tr_ext = np.linspace(0, 10, 50).reshape(-1, 1)
y_tr_ext = 2.5 * x_tr_ext.ravel() + 5.0 + rng.normal(0, 1.0, size=50)

# Fit Linear Regression vs. Decision Tree
lr_ext = LinearRegression().fit(x_tr_ext, y_tr_ext)
dt_ext = DecisionTreeRegressor(max_depth=4, random_state=42).fit(x_tr_ext, y_tr_ext)

# Test on extended domain [0, 20] (Extrapolation regime is (10, 20])
x_eval_ext = np.linspace(0, 20, 200).reshape(-1, 1)
preds_lr = lr_ext.predict(x_eval_ext)
preds_dt = dt_ext.predict(x_eval_ext)

# Figure 21.1: Extrapolation Failure of Decision Trees
plt.figure(figsize=(9, 5))
plt.scatter(x_tr_ext, y_tr_ext, alpha=0.7, edgecolors='black', label='Training Data (x in [0, 10])')
plt.plot(x_eval_ext, preds_lr, label='Linear Regression (Extrapolates Trend)', linewidth=2)
plt.plot(x_eval_ext, preds_dt, label='Decision Tree (Flat Plateau Extrapolation)', linewidth=2)
plt.axvline(10, linestyle='--', label='Training Domain Boundary (x = 10)')
plt.xlabel("Predictor X")
plt.ylabel("Target y")
plt.title("Figure 21.1: The Extrapolation Failure of Decision Trees Beyond Training Domain")
plt.legend()
plt.show()

print("Notice that for x > 10, the Decision Tree predicts a constant value (~30.0),")
print("completely failing to capture the continued upward linear trend.")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 22 MARKDOWN: Comparison with Other Algorithms
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 22 — Comparison with Other Algorithms

### 22.1 Comprehensive Comparative Matrix

The following matrix contrasts single Decision Trees against key supervised learning algorithms across 12 operational dimensions:

| Dimension | Decision Trees (CART) | Linear / Logistic Regression | Ridge / Lasso | k-Nearest Neighbors | Support Vector Machines | Random Forests | Gradient Boosted Trees (GBDT) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Linearity Assumption** | None (Non-parametric) | Strict linear combination | Strict linear combination | None (Local distance) | Linear or kernelized | None | None |
| **Nonlinear Modeling** | Inherent via step cuts | Requires polynomial terms | Requires polynomial terms | Inherent (local) | Excellent via RBF kernel | Inherent | Inherent |
| **Feature Interactions**| Inherent via nested splits| Requires explicit interaction terms | Requires explicit interaction terms | Implicit via distance | Implicit via kernel | Inherent | Inherent |
| **Feature Scaling** | **Completely invariant** | Sensitive (affects gradient) | **Crucial** (penalizes scale) | **Crucial** (Euclidean metric) | **Crucial** (margin calculation) | Completely invariant | Completely invariant |
| **Outlier Robustness** | Robust in $X$; MAE robust in $y$ | Highly vulnerable (OLS) | Vulnerable | Highly vulnerable in $X$ | Robust via hinge loss / C | Highly robust | Robust with Huber/MAE loss |
| **Interpretability** | High for shallow trees ($\le 4$) | High (coefficients) | High (sparse coefficients) | Low (instance lookup) | Low (dual weights) | Low (black box ensemble) | Low (black box ensemble) |
| **Training Speed** | Fast: $O(p \cdot n \log n)$ | Very fast: $O(p^2 n + p^3)$ | Fast (convex solvers) | Instant ($O(1)$ lazy learner) | Slow: $O(n^2)$ to $O(n^3)$ | Moderate: $M \times \text{Tree}$ | Moderate (sequential boosting) |
| **Inference Latency** | **Extremely fast** ($O(d)$) | Extremely fast ($O(p)$) | Extremely fast ($O(p)$) | Very slow: $O(n \cdot p)$ | Moderate ($O(N_{\text{SV}} \cdot p)$) | Moderate ($O(M \cdot d)$) | Moderate ($O(M \cdot d)$) |
| **Variance / Stability**| **High** (sample sensitive) | Low | Low (regularized) | Moderate to high | Low to moderate | **Low** (bagging reduces var)| Low to moderate |
| **Extrapolation** | **Zero** (flat plateaus) | Strong along linear slope | Strong along linear slope | Zero (bounded by neighbors) | Bounded by boundary | Zero (bounded by tree range) | Zero (unless linear base) |
| **Missing Value Handling**| Requires imputation in sklearn| Requires imputation | Requires imputation | Requires imputation | Requires imputation | Requires imputation in sklearn | Built-in native handling |
| **Probability Quality** | Poor (step-like, uncalibrated)| Good (calibrated log-odds) | Good (calibrated log-odds) | Moderate | Poor (requires Platt scaling) | Good (ensemble averaging) | Good |

---

### 22.2 Architectural Decision Framework

- **Deploy Decision Trees When**:
  - The business domain strictly mandates human-readable, auditable if-then rules for regulatory compliance (e.g. credit approvals, medical triage).
  - Fast, low-latency microsecond inference is required on edge devices.
  - Predictors have vastly different non-standardized scales and non-linear interactions.
- **Deploy Linear / Regularized Models When**:
  - The relationship between predictors and response is fundamentally additive and monotonic.
  - Extrapolation beyond observed ranges is required.
  - Predictor count $p$ exceeds sample size $n$ ($p \gg n$), where Lasso/Ridge shine.
- **Deploy Ensembles (Random Forest / GBDT) When**:
  - Predictive accuracy and generalization on complex tabular data are the primary objectives.
  - The business can trade individual-rule transparency for superior predictive performance.
"""))
    # -------------------------------------------------------------------------
    # CHAPTER 23 MARKDOWN: Debugging Laboratory
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 23 — Debugging Laboratory

This diagnostic laboratory reviews **20 realistic, high-impact bugs, anti-patterns, and conceptual mistakes** encountered when training and evaluating decision tree models in enterprise environments.

Each scenario provides:
1. The bug or flawed reasoning.
2. A technical explanation of why it fails.
3. The corrected code implementation.
4. The expected behavior and production takeaway.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: Debugging Scenarios 1 to 5
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 23 Code: Debugging Scenarios 1 to 5
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.model_selection import train_test_split

print("=== SCENARIO 1: Accidental Target Column Leakage ===")
# Bug: Passing full dataframe including target column into X
df_toy_leak = pd.DataFrame({'feature_A': [1, 2, 3, 4], 'target': [10, 20, 30, 40]})
try:
    # BAD CODE:
    # X_bad = df_toy_leak  # includes 'target'!
    # Corrected:
    X_fixed = df_toy_leak.drop(columns=['target'])
    y_fixed = df_toy_leak['target']
    tree_s1 = DecisionTreeRegressor().fit(X_fixed, y_fixed)
    print("Fixed S1: Target safely excluded. Predictors:", list(X_fixed.columns))
except Exception as e:
    print("S1 Error:", e)

print("\n=== SCENARIO 2: Forgetting Train/Test Split ===")
# Bug: Fitting and evaluating solely on the training sample
# Fix: Always partition data before fitting
X_s2, y_s2 = np.random.randn(100, 2), np.random.randint(0, 2, 100)
X_tr2, X_te2, y_tr2, y_te2 = train_test_split(X_s2, y_s2, test_size=0.2, random_state=42)
tree_s2 = DecisionTreeClassifier().fit(X_tr2, y_tr2)
print(f"Fixed S2: Evaluated on test set. Test Accuracy = {tree_s2.score(X_te2, y_te2):.2f}")

print("\n=== SCENARIO 3: Reporting 100% Training Score as Model Quality ===")
# Bug: Stating a tree is perfect because train score is 1.0
tree_unconstrained = DecisionTreeClassifier().fit(X_tr2, y_tr2)
print(f"Fixed S3: Train Accuracy = {tree_unconstrained.score(X_tr2, y_tr2):.2f} (Trivial memorization)")
print(f"Holdout Test Accuracy   = {tree_unconstrained.score(X_te2, y_te2):.2f} (True generalization)")

print("\n=== SCENARIO 4: Hyperparameter Tuning Directly on Test Set ===")
# Bug: Looping over max_depth and picking the one that maximizes test accuracy
# Fix: Tune on validation set or via cross-validation, then evaluate test set ONCE
print("Fixed S4: Hyperparameters must be tuned via KFold CV or Validation split to prevent test snooping.")

print("\n=== SCENARIO 5: Misinterpreting Gini Impurity ===")
# Misconception: Thinking Gini Impurity of 0.5 in binary classification means the model is 50% accurate.
# Reality: Gini = 0.5 indicates maximum disorder (equal 50/50 split between classes).
p = np.array([0.5, 0.5])
gini_val = 1.0 - np.sum(p ** 2)
print(f"Fixed S5: Gini impurity of [0.5, 0.5] is {gini_val:.2f} (Maximum uncertainty/impurity, not accuracy).")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 3: Debugging Scenarios 6 to 10
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 23 Code: Debugging Scenarios 6 to 10
import numpy as np
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier

print("=== SCENARIO 6: Incorrect Child Weighting in Impurity Reduction ===")
# Bug: Simple unweighted average of child impurities: (G_L + G_R) / 2
# Fix: Weighted by child sample counts: (n_L/n)*G_L + (n_R/n)*G_R
n_total, n_L, n_R = 100, 90, 10
g_L, g_R = 0.10, 0.45
weighted_g = (n_L / n_total) * g_L + (n_R / n_total) * g_R
unweighted_g = (g_L + g_R) / 2.0
print(f"Fixed S6: Weighted Gini = {weighted_g:.4f} vs Unweighted = {unweighted_g:.4f} (Weights are mandatory!)")

print("\n=== SCENARIO 7: Confusing Entropy with Gini Impurity ===")
# Misconception: Believing Gini and Entropy have the same scale
# Reality: Binary Gini ranges [0, 0.5]; Binary Entropy ranges [0, 1.0] bits
print("Fixed S7: Entropy scale is roughly 2x Gini. An impurity of 0.45 is moderate for entropy, but near-maximum for Gini.")

print("\n=== SCENARIO 8: Passing Invalid Regression Criterion ===")
# Bug: Setting criterion='gini' in DecisionTreeRegressor
try:
    DecisionTreeRegressor(criterion='gini').fit([[1], [2]], [1.0, 2.0])
except ValueError as e:
    print("Fixed S8 Caught expected error:", e)
    reg_fixed = DecisionTreeRegressor(criterion='squared_error').fit([[1], [2]], [1.0, 2.0])
    print("Fixed S8: Correct criterion='squared_error' initialized successfully.")

print("\n=== SCENARIO 9: Applying Poisson Criterion to Negative Target ===")
# Bug: Using criterion='poisson' with negative target values
try:
    DecisionTreeRegressor(criterion='poisson').fit([[1], [2]], [-1.0, 2.0])
except ValueError as e:
    print("Fixed S9 Caught expected error:", e)
    print("Fixed S9: Poisson deviance requires strictly non-negative targets (y >= 0).")

print("\n=== SCENARIO 10: Setting Maximum Depth Too High (Uncontrolled Growth) ===")
# Bug: Leaving max_depth=None on noisy dataset leads to 1000s of leaves memorizing noise
print("Fixed S10: Constrain max_depth (e.g. 4-8) or use cost-complexity pruning to bound depth.")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 4: Debugging Scenarios 11 to 15
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 23 Code: Debugging Scenarios 11 to 15
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score

print("=== SCENARIO 11: Setting min_samples_leaf Too High (Underfitting) ===")
# Bug: Setting min_samples_leaf=500 on a dataset of 600 samples produces a stump or fails to split
tree_shallow = DecisionTreeClassifier(min_samples_leaf=500).fit(np.random.randn(600, 2), np.random.randint(0, 2, 600))
print(f"Fixed S11: Over-constrained tree has node count = {tree_shallow.tree_.node_count} (Severe underfitting).")

print("\n=== SCENARIO 12: Misinterpreting Pruning Alpha (ccp_alpha) ===")
# Misconception: Setting ccp_alpha=100.0 expecting a finely pruned tree
# Reality: Massive alpha collapses the entire tree to the root leaf
tree_collapsed = DecisionTreeClassifier(ccp_alpha=100.0).fit(np.random.randn(100, 2), np.random.randint(0, 2, 100))
print(f"Fixed S12: Excessive ccp_alpha leaves only {tree_collapsed.tree_.node_count} node(s) (Root alone).")

print("\n=== SCENARIO 13: Comparing Trees Trained on Different Data Splits ===")
# Bug: Comparing Model A on fold 1 vs Model B on fold 2
print("Fixed S13: Fair model comparison requires identical train/test splits or aligned cross-validation folds.")

print("\n=== SCENARIO 14: Fitting Preprocessing Before Cross-Validation (Data Leakage) ===")
# Bug: Fitting scaler on full X, then running cross_val_score
# Fix: Enclose preprocessor and tree inside Pipeline
pipe_s14 = Pipeline([
    ('scaler', StandardScaler()),
    ('tree', DecisionTreeClassifier(max_depth=3, random_state=42))
])
scores_s14 = cross_val_score(pipe_s14, np.random.randn(100, 3), np.random.randint(0, 2, 100), cv=3)
print(f"Fixed S14: Preprocessing wrapped inside Pipeline. Safe CV mean = {scores_s14.mean():.3f}")

print("\n=== SCENARIO 15: Mishandling Categorical Features ===")
# Bug: Passing raw string columns directly to DecisionTreeClassifier
print("Fixed S15: Scikit-learn decision trees require numeric encoding (e.g. OneHotEncoder or OrdinalEncoder).")
"""))

    # -------------------------------------------------------------------------
    # CODE CELL 5: Debugging Scenarios 16 to 20
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Chapter 23 Code: Debugging Scenarios 16 to 20
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import classification_report

print("=== SCENARIO 16: Ignoring Severe Class Imbalance ===")
# Bug: Training standard tree on 98% majority class dataset
y_imb = np.array([0]*98 + [1]*2)
X_imb = np.random.randn(100, 2)
tree_imb = DecisionTreeClassifier(class_weight='balanced', random_state=42).fit(X_imb, y_imb)
print("Fixed S16: Used class_weight='balanced' to adjust node weighting for minority class.")

print("\n=== SCENARIO 17: Interpreting Feature Importance as Causation ===")
# Misconception: High feature_importances_ means intervening on X will directly alter y.
# Reality: Feature importance measures statistical split correlation, not causal direction.
print("Fixed S17: Always distinguish predictive association from causal mechanisms.")

print("\n=== SCENARIO 18: Selecting Decision Threshold Using Test Set Labels ===")
# Bug: Finding optimal F1 threshold by testing thresholds on test set
print("Fixed S18: Decision threshold must be tuned on Validation fold; test set is strictly for final audit.")

print("\n=== SCENARIO 19: Misinterpreting Predicted Leaf Probabilities ===")
# Misconception: A leaf with 1 sample of class 1 has a true population probability of 100%.
# Reality: Small leaves produce uncalibrated probabilities with extreme sample variance.
print("Fixed S19: Leaf probabilities are sample proportions, not well-calibrated posterior probabilities.")

print("\n=== SCENARIO 20: Assuming Pruning Always Improves Test Performance ===")
# Misconception: Expecting pruning to always increase test accuracy
# Reality: If true data relationship is highly intricate and sample size is massive, pruning may underfit.
print("Fixed S20: Pruning trades bias for variance; evaluate cross-validation score to verify benefit.")
"""))

    return cells
