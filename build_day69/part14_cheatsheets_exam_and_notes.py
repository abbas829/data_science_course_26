"""
part14_cheatsheets_exam_and_notes.py
Sections 23, 24 & 25: Cheat Sheets, Final Mastery Examination, and Study Notes
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 23: CHEAT SHEETS AND PRACTICAL REFERENCE TABLES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 23 — Cheat Sheets and Practical Reference Tables

This section aggregates **5 rapid-reference cheat sheets** covering formulas, hyperparameters, algorithm selection, evaluation metrics, and debugging fixes.

---

### Cheat Sheet A: Mathematical Formulas

| Mathematical Quantity | Closed-Form Expression | Practical Meaning |
| :--- | :--- | :--- |
| **Squared-Error Gradient** | $g_i = \hat{y}_i - y_i$ | Signed residual error ($\hat{y} - y$). |
| **Squared-Error Hessian** | $h_i = 1.0$ | Constant unit curvature everywhere. |
| **Logistic Loss Gradient** | $g_i = p_i - y_i = \sigma(\hat{y}_i) - y_i$ | Probability prediction error ($p - y \in [-1, 1]$). |
| **Logistic Loss Hessian** | $h_i = p_i(1 - p_i)$ | Bernoulli variance ($h_i \in (0, 0.25]$). |
| **Optimal Leaf Weight ($w_j^*$)** | $w_j^* = -\frac{G_j}{H_j + \lambda}$ | Second-order regularized Newton step. |
| **L1 Soft-Thresholding** | $S(G_j, \alpha) = \text{sign}(G_j)\max(\|G_j\| - \alpha, 0)$ | Sparsity operator forcing $w_j^* = 0$ if $\|G_j\| \le \alpha$. |
| **L1-Regularized Leaf Weight** | $w_j^* = -\frac{S(G_j, \alpha)}{H_j + \lambda}$ | Combined Elastic Net optimal leaf weight. |
| **Regularized Split Gain** | $\text{Gain} = \frac{1}{2}\left[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}\right] - \gamma$ | Objective reduction minus leaf penalty $\gamma$. |

---

### Cheat Sheet B: Core Hyperparameter Tuning Guide

| Parameter | Meaning | Increase When... | Decrease When... | Over/Underfitting Risk |
| :--- | :--- | :--- | :--- | :--- |
| `learning_rate` ($\eta$) | Step shrinkage | Convergence is too slow | Loss oscillates or overshoots | Higher $\to$ Overfitting; Lower $\to$ Underfitting |
| `n_estimators` ($M$) | Boosting rounds | Model is underfitting | Validation loss starts climbing | Higher $\to$ Overfitting; Lower $\to$ Underfitting |
| `max_depth` | Tree interaction depth | Complex interactions exist | Model memorizes noise | Higher $\to$ Overfitting; Lower $\to$ Underfitting |
| `min_child_weight` | Min leaf Hessian sum | Leaves isolate outliers | Model fails to split real groups | Higher $\to$ Underfitting; Lower $\to$ Overfitting |
| `gamma` | Min split gain penalty | Trees grow too complex | Model fails to branch | Higher $\to$ Underfitting; Lower $\to$ Overfitting |
| `reg_lambda` | L2 leaf shrinkage | High variance in weights | Predictions are over-shrunk | Higher $\to$ Underfitting; Lower $\to$ Overfitting |
| `reg_alpha` | L1 leaf sparsity | Need sparse leaf weights | Useful splits are zeroed out | Higher $\to$ Underfitting; Lower $\to$ Overfitting |
| `subsample` | Row sampling fraction | Model has high variance | Gradient variance too high | Higher $\to$ More variance; Lower $\to$ More bias |

---

### Cheat Sheet C: Modern Algorithm Selection Matrix

| Scenario / Constraint | Recommended Architecture | Primary Justification |
| :--- | :--- | :--- |
| Small Tabular ($N < 10,000$) | `GradientBoostingRegressor` | Exact split thresholds, zero binning distortion. |
| Large Tabular ($N \ge 10,000$) | `HistGradientBoostingRegressor` | 256-bin discretization, $O(n_{\text{bins}})$ speedup, native NaNs. |
| Maximum Tabular Performance | `XGBoost` | Full second-order optimization, $\gamma/\lambda/\alpha$ regularizers. |
| Ultra-Large Scale ($N > 10^6$) | `LightGBM` | Leaf-wise best-first growth, GOSS sampling, EFB bundling. |
| High-Cardinality Categoricals | `CatBoost` | Ordered Target Statistics, zero target leakage, oblivious trees. |

---

### Cheat Sheet D: Model Evaluation Metrics

| Metric | Task | Formulation | Key Strength | Limitation |
| :--- | :--- | :--- | :--- | :--- |
| **RMSE** | Regression | $\sqrt{\frac{1}{n}\sum(y - \hat{y})^2}$ | Heavily penalizes large errors. | Sensitive to outliers. |
| **MAE** | Regression | $\frac{1}{n}\sum \|y - \hat{y}\|$ | Robust to outliers (median). | Less sensitive to extreme tails. |
| **$R^2$** | Regression | $1 - \frac{\text{SS}_{\text{res}}}{\text{SS}_{\text{tot}}}$ | Scale-invariant variance explained. | Can be misleading on non-linear fits. |
| **ROC-AUC** | Classification | $\int \text{TPR} \, d(\text{FPR})$ | Threshold-independent ranking power. | Insensitive to class imbalance prevalence. |
| **PR-AUC** | Classification | $\int \text{Precision} \, d(\text{Recall})$ | Excellent for rare event detection. | Baseline equals positive class prevalence. |
| **Brier Score** | Classification | $\frac{1}{n}\sum(y - p)^2$ | Evaluates probability calibration. | Dependent on class base rate. |

---

### Cheat Sheet E: Production Debugging Symptoms & Fixes

| Symptom | Likely Cause | Production Fix |
| :--- | :--- | :--- |
| Loss diverges to infinity | Inverted gradient sign ($g = y - \hat{y}$) | Set $g = \hat{y} - y$ (direction of descent is $-g$). |
| Division by zero in leaf weight | $H + \lambda = 0$ (no L2 regularization) | Set $\lambda \ge 1.0$ to guarantee positive denominator. |
| Sigmoid overflow on extreme scores | `exp(-z)` on large negative $z$ | Use branch-stable sigmoid formulation. |
| Trees fail to split (single stump) | `gamma` or `min_child_weight` set too high | Lower $\gamma \to 0.0$ and verify Hessian scale. |
| Optimistic CV scores fail on test set | Preprocessing fitted before splitting | Move imputer/encoder inside scikit-learn `Pipeline`. |
| 99% accuracy but zero recall | Imbalanced data evaluated with accuracy | Optimize decision threshold for F1 / PR-AUC. |
"""))

    # -------------------------------------------------------------------------
    # SECTION 24: FINAL MASTERY EXAMINATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 24 — Final Mastery Examination: 20 Assessment Questions

---

### Examination Questions

1. *(Multiple Choice)* In second-order boosting, what role does the Hessian $h_i$ play in calculating optimal leaf weights?
   - A) It defines the tree depth.
   - B) It acts as an adaptive curvature metric scaling the step size inversely: $w^* \propto -G / H$.
   - C) It counts the number of features.
   - D) It replaces the learning rate entirely.

2. *(Multiple Choice)* For binary logistic loss, what is the maximum possible value of the Hessian $h_i = p_i(1 - p_i)$?
   - A) 1.0
   - B) 0.50
   - C) 0.25
   - D) 0.00

3. *(Mathematical)* A leaf contains 3 observations with gradients $[-0.5, -0.7, -0.8]$ and Hessians $[0.2, 0.25, 0.15]$. If $\lambda = 1.4$, compute the optimal leaf weight $w^*$ by hand.

4. *(Multiple Choice)* What is the primary difference between L1 regularization ($\alpha$) and L2 regularization ($\lambda$) on leaf weights?
   - A) L1 shrinks weights smoothly; L2 produces exact zeros.
   - B) L1 can force leaf weights to become exactly zero (sparsity); L2 shrinks weights continuously toward zero.
   - C) L1 increases tree depth; L2 decreases tree depth.
   - D) L1 only applies to classification; L2 only applies to regression.

5. *(Mathematical)* A proposed split has $G_L = -4.0, H_L = 2.0, G_R = +4.0, H_R = 2.0$. If $\lambda = 0.0$ and $\gamma = 3.0$, compute the split gain. Should the split be accepted or rejected?

6. *(Short Answer)* Why does `HistGradientBoostingRegressor` run dramatically faster than classical `GradientBoostingRegressor` on a dataset of 100,000 rows?

7. *(Debugging)* A data scientist sets `min_child_weight=15.0` in an XGBoost binary classification model with 85:15 class imbalance, and finds the trees never split. Explain the root cause.

8. *(Multiple Choice)* How does native missing-value handling in modern boosted trees route instances with `NaN` during inference?
   - A) It replaces them with the column mean.
   - B) It drops the instances entirely.
   - C) It routes them along a learned default branch chosen during split finding.
   - D) It routes them randomly to either child with equal probability.

9. *(Short Answer)* Explain why evaluating early stopping on the final holdout test set corrupts generalization estimates.

10. *(Multiple Choice)* Which boosting framework uses **Oblivious (Symmetric) Decision Trees**?
    - A) Classical Scikit-Learn GBDT
    - B) XGBoost
    - C) LightGBM
    - D) CatBoost

11. *(Mathematical)* Compute the soft-thresholding value $S(G, \alpha)$ for $G = -3.5$ and $\alpha = 1.0$.

12. *(Short Answer)* What is the "histogram subtraction trick," and how does it save compute during tree building?

13. *(Multiple Choice)* What tree-growth strategy does LightGBM use by default?
    - A) Level-wise (depth-first)
    - B) Leaf-wise (best-first)
    - C) Oblivious (symmetric)
    - D) Random recursive partitioning

14. *(Scenario)* A model predicting credit default achieves 99.2% accuracy on a dataset where 0.8% of borrowers default. Explain why accuracy is an invalid metric and state two superior alternatives.

15. *(Mathematical)* If a binary classification booster outputs a raw log-odds score of $\hat{y}_i = -2.197$, compute the estimated probability $p_i = \sigma(\hat{y}_i)$.

16. *(Short Answer)* Why are decision trees incapable of extrapolating linear trends in time-series forecasting?

17. *(Multiple Choice)* In Stochastic Gradient Boosting, row subsampling (`subsample < 1.0`) is performed:
    - A) With replacement (bootstrap)
    - B) Without replacement
    - C) Across features only
    - D) Only on the final tree

18. *(Debugging)* An engineer fits `SimpleImputer` on the entire dataset before calling `train_test_split`. Name the specific flaw and explain how to fix it.

19. *(Scenario)* In a medical diagnosis application, a False Negative (missing a sick patient) costs $\$500$, while a False Positive costs $\$20$. Would you expect the optimal decision threshold $\tau^*$ to be higher or lower than $0.50$? Explain.

20. *(Short Answer)* Explain why Permutation Importance evaluated on a test set is superior to training-set Gini impurity importance (MDI).

---

### Separate Answer Key

**Ans 1**: **B**. It acts as an adaptive curvature metric scaling the step size inversely: $w^* \propto -G / H$.
**Ans 2**: **C**. 0.25 (achieved when $p = 0.5$, since $0.5 \times 0.5 = 0.25$).
**Ans 3**: $G = -0.5 - 0.7 - 0.8 = -2.0$. $H = 0.2 + 0.25 + 0.15 = 0.60$. $w^* = -\frac{-2.0}{0.60 + 1.4} = -\frac{-2.0}{2.0} = +1.00$.
**Ans 4**: **B**. L1 can force leaf weights to become exactly zero (sparsity); L2 shrinks weights continuously toward zero.
**Ans 5**: Parent $G = -4.0 + 4.0 = 0 \implies \text{Parent score} = 0$. Left score $= (-4)^2 / 2 = 8.0$. Right score $= (4)^2 / 2 = 8.0$. $\text{Gain} = \frac{1}{2}(8.0 + 8.0 - 0) - 3.0 = 8.0 - 3.0 = 5.0$. Because $\text{Gain} = 5.0 > 0$, **ACCEPT SPLIT**.
**Ans 6**: Exact splitting requires sorting 100,000 floats repeatedly ($O(n \log n)$). Histogram binning pre-discretizes values into 256 bins once ($O(n)$) and evaluates only 255 thresholds ($O(256)$) at each node, achieving order-of-magnitude acceleration.
**Ans 7**: In binary classification, $h_i = p_i(1-p_i) \le 0.25$. Confident points have $h_i \approx 0.01$. A leaf needs a Hessian sum $\ge 15.0$, requiring over 60 to 150 samples! The threshold was set too high for the scale of Bernoulli Hessians.
**Ans 8**: **C**. It routes them along a learned default branch chosen during split finding.
**Ans 9**: The test set governs when the sequential ensemble stops training, leaking test information into model selection and yielding optimistically biased performance estimates.
**Ans 10**: **D**. CatBoost.
**Ans 11**: $G < -\alpha \implies S(G, \alpha) = G + \alpha = -3.5 + 1.0 = -2.5$.
**Ans 12**: $H_{\text{sibling}} = H_{\text{parent}} - H_{\text{child}}$. After building one child's histogram, the sibling's histogram is computed via subtraction, cutting construction time in half.
**Ans 13**: **B**. Leaf-wise (best-first).
**Ans 14**: A trivial classifier predicting the majority class achieves 99.2% accuracy while identifying zero defaults. Replace with **PR-AUC (Average Precision)** and **Recall at fixed Precision** (or F1-score).
**Ans 15**: $p_i = \frac{1}{1 + e^{-(-2.197)}} = \frac{1}{1 + e^{2.197}} = \frac{1}{1 + 9.0} = 0.100$.
**Ans 16**: Decision trees partition feature space into orthogonal boxes with constant leaf values; outside the training bounds $[x_{\min}, x_{\max}]$, predictions plateau at a flat constant.
**Ans 17**: **B**. Without replacement.
**Ans 18**: Data leakage. Imputing before splitting incorporates test set distribution values into training features. Fix by embedding `SimpleImputer` inside a scikit-learn `Pipeline` fitted strictly on train folds.
**Ans 19**: **Lower than 0.50** (e.g., $\tau \approx 0.10$ to $0.20$). Because missing a sick patient is $25\times$ more expensive than a false alarm, the threshold must be lowered to capture more positive cases (higher recall).
**Ans 20**: MDI is computed on training data and artificially inflates high-cardinality continuous features. Permutation Importance evaluates true generalization drop on unseen holdout test data.

---

### Scoring Rubric

- **90–100% (18–20 Correct)**: **Advanced Mastery**: Ready to architect, optimize, and debug production boosting systems.
- **80–89% (16–17 Correct)**: **Strong Competence**: Solid grasp of second-order optimization and hyperparameters. Review minor edge cases.
- **70–79% (14–15 Correct)**: **Developing Practitioner**: Review Hessian derivations, split gain, and leakage prevention.
- **Below 70% (< 14 Correct)**: Re-read Sections 2–6 and work through the hands-on coding exercises.
"""))

    # -------------------------------------------------------------------------
    # SECTION 25: FINAL REVISION AND STUDY NOTES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 25 — Final Revision and Study Notes

### 25.1 The 15 Most Important Concepts Mastered Today

1. **Second-Order Optimization**: Modern boosting uses both gradients ($g_i$) and Hessians ($h_i$) via second-order Taylor expansions.
2. **Loss Curvature**: The Hessian describes local loss curvature and scales the step size inversely.
3. **Squared Error vs. Logistic Curvature**: Squared error has constant $h=1$; logistic loss has Bernoulli variance $h=p(1-p) \le 0.25$.
4. **Optimal Leaf Weight**: $w_j^* = -\frac{G_j}{H_j + \lambda}$ is the closed-form regularized Newton step.
5. **Split Gain Equation**: $\text{Gain} = \frac{1}{2}[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}] - \gamma$ drives tree construction.
6. **L2 Shrinkage ($\lambda$)**: Smoothly shrinks leaf weights toward zero, preventing extreme steps on noisy partitions.
7. **L1 Soft-Thresholding ($\alpha$)**: Induces exact sparsity, forcing leaf weights to $0.00$ when $|G_j| \le \alpha$.
8. **Pre-Pruning via Gamma ($\gamma$)**: Rejects splits whose gain does not exceed the leaf penalty cost.
9. **Native Missing-Value Routing**: Trees learn optimal default routing directions for missing values during split finding.
10. **Histogram Binning**: Pre-discretizes features into 256 bins, accelerating split search from $O(n \log n)$ to $O(256)$.
11. **Leaf-Wise Growth (LightGBM)**: Best-first leaf splitting maximizes loss reduction per leaf but requires depth constraints.
12. **Ordered Boosting (CatBoost)**: Eliminates target leakage and prediction shift via permutation-ordered models.
13. **Oblivious Trees (CatBoost)**: Symmetric decision rules enable vectorised SIMD hardware inference execution.
14. **Leakage Prevention**: All transformations must be encapsulated inside pipelines fitted strictly on training folds.
15. **Cost-Sensitive Thresholding**: Aligning classification thresholds with real-world financial cost matrices.

---

### 25.2 Suggested Two-Hour Revision Plan
- **00:00 – 00:30**: Re-derive $w_j^* = -G / (H + \lambda)$ and the split gain equation on paper from memory.
- **00:30 – 01:00**: Review Cheat Sheets A, B, and C; verify the differences between XGBoost, LightGBM, and CatBoost.
- **01:00 – 01:30**: Code `stable_sigmoid`, `calculate_split_gain`, and `soft_threshold` in a blank Python session.
- **01:30 – 02:00**: Retake the 20-question Mastery Examination under timed exam conditions.

---

### 25.3 Preview of Week 10 Day 70

Tomorrow, on **Day 70**, we continue our advanced ensemble exploration:

**Week 10, Day 70: LightGBM and CatBoost Concepts — Histogram-Based Learning, Efficient Tree Growth, Categorical Features, and Practical Comparison**

Topics to be covered:
- **LightGBM Internals**: GOSS mathematical expectations, EFB graph coloring heuristics, and categorical histogram binning.
- **CatBoost Internals**: Ordered Target Statistics derivations, handling combinations of categorical features, and GPU training acceleration.
- **High-Throughput Enterprise Benchmarking**: Profiling memory, training throughput, and inference latency on 1,000,000+ row datasets.
"""))

    return cells
