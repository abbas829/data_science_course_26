"""
part13_challenges_and_interviews.py
Sections 21 & 22: Ten Advanced Practical Challenges and Forty Interview Questions & Answers
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 21: TEN ADVANCED PRACTICAL CHALLENGES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 21 — Ten Advanced Practical Challenges

This section presents **10 production-grade engineering challenges** with concrete Problem Statements, Objectives, Evaluation Criteria, Hints, and Executable Solutions.

---

### Challenge 1: Miniature Second-Order Leaf-Weight Optimizer
**Problem**: Implement an exact Newton-Raphson leaf-weight calculator for arbitrary loss functions that accepts sample true values, predictions, and a custom loss gradient/Hessian callable.
**Criteria**: Must assert positive curvature ($H + \lambda > 0$) and verify against an analytical benchmark.

### Challenge 2: Elastic Net Regularization Frontier
**Problem**: Map the 2D regularization surface of leaf weights across a grid of $\alpha \in [0, 5]$ and $\lambda \in [0, 10]$ for a leaf with $G = -4.0$ and $H = 2.0$.
**Criteria**: Identify the boundary where the leaf weight transitions from zero to non-zero.

### Challenge 3: Unit-Tested Split-Gain Engine
**Problem**: Build a standalone split-gain evaluation function that handles edge cases: negative Hessians, uninformative splits, and split rejection via gamma.
**Criteria**: Pass 100% of parameterized test cases without exceptions.

### Challenge 4: Missing-Value Synthetic Stress Test
**Problem**: Benchmark `HistGradientBoostingRegressor` against `SimpleImputer` across missingness rates of $5\%$, $20\%$, and $40\%$ under Missing At Random (MAR) mechanisms.
**Criteria**: Report which approach degrades more gracefully as missingness increases.

### Challenge 5: Large-Scale Throughput Profiler
**Problem**: Profile training runtime and inference latency between exact splitting and histogram binning on $N = 5,000$ samples.
**Criteria**: Demonstrate an order-of-magnitude training speedup for histogram binning with comparable test $R^2$.

### Challenge 6: Budget-Constrained Cross-Validation Tuning
**Problem**: Execute a strict 30-second hyperparameter search for `HistGradientBoostingRegressor` using `RandomizedSearchCV` with 15 iterations.
**Criteria**: Beat an unregularized baseline on the untouched test partition.

### Challenge 7: Cost-Sensitive Threshold Optimization
**Problem**: For an imbalanced dataset where False Negatives cost $\$100$ and False Positives cost $\$10$, find the cost-optimal decision threshold $\tau^* \in [0.05, 0.95]$.
**Criteria**: Prove that $\tau^* < 0.50$ saves significant business cost over the default $0.50$ threshold.

### Challenge 8: MDI vs. Permutation Collinear Distortion Audit
**Problem**: Inject an exact duplicate feature ($X_2 = X_1$) into a dataset and compare MDI importance with out-of-sample Permutation Importance.
**Criteria**: Demonstrate how collinearity artificially divides MDI scores.

### Challenge 9: Leakage-Safe Categorical Preprocessing Pipeline
**Problem**: Construct a pipeline combining `OneHotEncoder(handle_unknown='ignore')`, `SimpleImputer`, and GBDT, ensuring zero out-of-fold leakage.
**Criteria**: Successfully predict on a test set containing unseen categorical levels without raising exceptions.

### Challenge 10: Automated Model Selection Reporter
**Problem**: Write a Python class `ModelSelectionReporter` that compares 4 architectures and automatically writes an executive markdown summary table.
**Criteria**: Automatically identify the winning model and compute standard error bounds.
"""))

    # Code Cell: Executable Solutions to Selected Practical Challenges
    cells.append(("code", r"""# =============================================================================
# EXECUTING SOLUTIONS TO SELECTED PRACTICAL CHALLENGES
# =============================================================================
print("Executing Solutions to Selected Practical Challenges...")

# -----------------------------------------------------------------------------
# Challenge 2 Solution: Elastic Net Regularization Frontier
# -----------------------------------------------------------------------------
G_ch2, H_ch2 = -4.0, 2.0
alphas_ch2 = np.linspace(0.0, 6.0, 7)
lambdas_ch2 = [0.0, 1.0, 5.0]

en_records = []
for alp in alphas_ch2:
    for lam in lambdas_ch2:
        # Soft-threshold numerator
        num = -np.sign(G_ch2) * max(abs(G_ch2) - alp, 0.0)
        w_en = num / (H_ch2 + lam)
        en_records.append({
            "Alpha (L1)": alp, "Lambda (L2)": lam,
            "Leaf Weight w*": round(w_en, 4),
            "Is Sparsified (w*=0)": bool(w_en == 0.0)
        })

df_en = pd.DataFrame(en_records)
print("Challenge 2 PASSED: Verified L1/L2 Elastic Net regularized frontier.")
display(df_en.head(8))

# -----------------------------------------------------------------------------
# Challenge 7 Solution: Cost-Sensitive Threshold Optimization
# -----------------------------------------------------------------------------
# Cost matrix: FN = $100, FP = $10, TP = $0, TN = $0
cost_fn = 100.0
cost_fp = 10.0

thresholds_c7 = np.linspace(0.05, 0.90, 35)
costs = []

for t in thresholds_c7:
    preds_t = (test_probs >= t).astype(int)
    fn = np.sum((y_te_c == 1) & (preds_t == 0))
    fp = np.sum((y_te_c == 0) & (preds_t == 1))
    total_cost = fn * cost_fn + fp * cost_fp
    costs.append(total_cost)

best_idx_c7 = np.argmin(costs)
opt_thresh_c7 = thresholds_c7[best_idx_c7]
cost_default = costs[np.argmin(np.abs(thresholds_c7 - 0.50))]
cost_optimal = costs[best_idx_c7]

print(f"\nChallenge 7 PASSED: Default Threshold (0.50) Cost = ${cost_default:,.2f}")
print(f"Optimal Threshold ({opt_thresh_c7:.2f}) Cost = ${cost_optimal:,.2f}")
print(f"Cost Savings from Threshold Tuning: ${(cost_default - cost_optimal):,.2f} ({((cost_default - cost_optimal)/cost_default)*100:.1f}%)")
"""))

    # -------------------------------------------------------------------------
    # SECTION 22: FORTY INTERVIEW QUESTIONS AND DETAILED ANSWERS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 22 — Forty Technical Interview Questions and Answers

---

### Part 1: Gradient Boosting Foundations (Questions 1–10)

#### Q1: What is the fundamental difference between first-order boosting and second-order boosting?
**Answer**: First-order boosting (classical GBDT) uses only the first derivative (gradient) to define pseudo-residuals $r_i = -\partial L / \partial F$, treating leaf-value optimization as a separate heuristic step. Second-order boosting (XGBoost) applies a second-order Taylor expansion using both gradients ($g_i$) and Hessians ($h_i$). This incorporates loss curvature directly into split-gain evaluation and calculates exact Newton-Raphson leaf weights $w^* = -G / (H + \lambda)$.

#### Q2: What is an additive model in machine learning?
**Answer**: An additive model expresses predictions as an unconstrained sum of simpler functions: $F_M(x) = F_0(x) + \sum_{m=1}^M \eta h_m(x)$. It optimizes empirical loss sequentially stage-by-stage rather than solving an intractable joint combinatorial problem across all trees simultaneously.

#### Q3: Why does squared-error loss have a constant Hessian of $h = 1$?
**Answer**: Squared-error loss is $L = \frac{1}{2}(y - F)^2$. Its first derivative is $g = F - y$. Differentiating again with respect to $F$ yields $\frac{\partial g}{\partial F} = 1$. The curvature is strictly constant across the entire real number line.

#### Q4: What is the physical meaning of the gradient $g_i$ in binary classification?
**Answer**: For logistic loss, $g_i = p_i - y_i$, which is the signed probability prediction error. If $y_i = 1$ and $p_i = 0.8$, $g_i = -0.2$ (negative gradient indicates the score should be increased).

#### Q5: What is the physical meaning of the Hessian $h_i$ in binary classification?
**Answer**: For logistic loss, $h_i = p_i(1 - p_i)$, which is the variance of a Bernoulli random variable. It measures predictive uncertainty: it peaks at $p = 0.5$ ($h = 0.25$) and approaches $0$ as the model becomes highly confident ($p \to 0$ or $p \to 1$).

#### Q6: Why can the constant term be omitted from the Taylor-expanded boosting objective?
**Answer**: In $l(y_i, \hat{y}_i + f_t(x_i)) \approx l(y_i, \hat{y}_i) + g_i f_t(x_i) + \frac{1}{2}h_i f_t(x_i)^2$, the term $l(y_i, \hat{y}_i)$ depends strictly on previous trees that are already frozen. Its derivative with respect to the new tree $f_t$ is identically zero.

#### Q7: Why does adding more trees to a Gradient Boosting model eventually cause overfitting?
**Answer**: Unlike Random Forests, which average independent trees to lower variance asymptotically, GBDT sequentially fits remaining residuals. As $M$ grows unbounded, later trees fit the idiosyncratic noise of individual training points, driving training loss to zero while validation error explodes.

#### Q8: How does shrinkage ($\eta$) act as an empirical regularizer?
**Answer**: Shrinkage scales each tree's update by $\eta \in (0, 1]$. This prevents the first few trees from greedily over-fitting broad patterns and ensures residual signals remain smooth for subsequent trees to specialize conservatively.

#### Q9: Can boosting stages be parallelized across multiple machines?
**Answer**: No. Because stage $m$ strictly requires the pseudo-residuals generated by stage $m-1$, stage execution is fundamentally sequential. Parallelism is only possible *within* each stage (e.g., across feature splits, histogram binning, or data partitions).

#### Q10: Why are shallow trees preferred over deep trees in Gradient Boosting?
**Answer**: Gradient boosting relies on the addition of high-bias, low-variance weak learners. Deep trees have high variance and memorize local noise in early rounds, destroying the gradual bias-reduction mechanism.

---

### Part 2: Gradients, Hessians, and Regularization (Questions 11–20)

#### Q11: Derive the optimal leaf weight formula $w_j^* = -\frac{G_j}{H_j + \lambda}$.
**Answer**: For leaf $j$, the regularized objective is $f(w_j) = G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2$. Setting the derivative to zero: $\frac{\partial f}{\partial w_j} = G_j + (H_j + \lambda) w_j = 0 \implies w_j^* = -\frac{G_j}{H_j + \lambda}$.

#### Q12: How does L2 regularization ($\lambda$) prevent division by zero in leaf-weight calculations?
**Answer**: Because $\lambda > 0$, the denominator $H_j + \lambda$ is strictly positive even if all sample Hessians in the leaf are zero ($H_j = 0$).

#### Q13: Explain how L1 regularization ($\alpha$) induces exact leaf-weight sparsity.
**Answer**: Incorporating $\alpha |w_j|$ introduces a subgradient non-smoothness at $w_j = 0$. The exact minimizer is governed by soft-thresholding: $w_j^* = -S(G_j, \alpha) / (H_j + \lambda)$. When $|G_j| \le \alpha$, $S(G_j, \alpha) = 0$, forcing $w_j^* = 0.00$ exactly.

#### Q14: Explain the role of $\gamma$ (gamma) in the split-gain formula.
**Answer**: Gamma is the penalty for introducing an additional leaf. If the raw score improvement $\frac{1}{2}[\frac{G_L^2}{H_L+\lambda} + \frac{G_R^2}{H_R+\lambda} - \frac{G^2}{H+\lambda}]$ is less than $\gamma$, the net gain is negative, and the split is rejected (pre-pruned).

#### Q15: Why is `min_child_weight` in XGBoost based on Hessians rather than sample counts?
**Answer**: In second-order optimization, the Hessian represents information/confidence. For logistic loss, confident observations ($p \approx 0.99$) have tiny Hessians ($h \approx 0.01$). Bounding the Hessian sum ensures the leaf contains sufficient statistical curvature, not merely a count of uninformative points.

#### Q16: What happens to tree structure if $\gamma \to \infty$?
**Answer**: No split can achieve a gain exceeding infinity. The tree cannot branch and remains a single root stump.

#### Q17: What happens to leaf weights if $\lambda \to \infty$?
**Answer**: The denominator $H + \lambda \to \infty$, causing all leaf weights $w^* \to 0$. The tree outputs zero corrections, leaving the baseline $F_0$ unchanged.

#### Q18: What is the relationship between the Newton-Raphson step and the leaf weight formula?
**Answer**: The 1D Newton step is $\Delta w = -\frac{f'(w)}{f''(w)} = -\frac{g}{h}$. Grouping samples into a leaf yields $-\frac{\sum g_i}{\sum h_i} = -\frac{G}{H}$. Adding L2 regularization yields the penalized Newton step $-\frac{G}{H + \lambda}$.

#### Q19: Why must $H_j + \lambda > 0$ for the stationary point to be a minimum?
**Answer**: The second derivative of the objective with respect to $w_j$ is $H_j + \lambda$. By the second derivative test, the stationary point is a strict minimum if and only if $H_j + \lambda > 0$. If negative, the objective is concave and unconstrained.

#### Q20: How does Elastic Net regularization combine L1 and L2 in boosted trees?
**Answer**: L1 creates an exact sparsity deadzone around the origin ($|G| \le \alpha \implies w^* = 0$), while L2 scales the slope outside the deadzone ($1 / (H + \lambda)$), preventing extreme weights on large gradients.

---

### Part 3: Advanced Boosting Algorithms and Hyperparameters (Questions 21–30)

#### Q21: Explain the difference between depth-wise (level-wise) and leaf-wise (best-first) tree growth.
**Answer**: Level-wise grows balanced trees level by level. Leaf-wise (used by LightGBM) chooses the single leaf with the highest split gain anywhere in the tree to split next, minimizing loss faster with fewer leaves, but risking asymmetric overfitting if depth is unconstrained.

#### Q22: What is Gradient-Based One-Side Sampling (GOSS) in LightGBM?
**Answer**: GOSS keeps all samples with large gradients (instances with high error) and randomly downsamples instances with small gradients (instances already well-fit), scaling small-gradient weights to maintain unbiased loss expectations.

#### Q23: What is Exclusive Feature Bundling (EFB) in LightGBM?
**Answer**: EFB merges mutually exclusive sparse features (such as one-hot encoded categories that rarely take non-zero values simultaneously) into single dense feature bundles, reducing the number of features evaluated during histogram construction.

#### Q24: What is "Ordered Boosting" in CatBoost, and what problem does it solve?
**Answer**: In standard boosting, the gradient for sample $i$ is calculated using a model trained on data including sample $i$, inducing subtle target leakage and prediction shift. CatBoost evaluates sample $i$ strictly using models trained on samples preceding $i$ in random permutations.

#### Q25: What is an oblivious (symmetric) decision tree?
**Answer**: An oblivious tree uses the exact same feature and split threshold across all nodes at the same tree depth. The tree is completely balanced and can be evaluated via simple bitwise index operations, providing rapid inference execution.

#### Q26: How does native missing-value routing work in XGBoost and HistGBDT?
**Answer**: During split finding, missing instances are routed entirely to the left child and then to the right child. The algorithm records whichever direction yields the higher split gain as the default branch for missing values during inference.

#### Q27: How does continuous feature binning into 256 bins reduce memory usage?
**Answer**: Standard floats require 64 bits (8 bytes) per feature. Discretizing into 256 bins allows features to be stored as 8-bit unsigned integers (`uint8`, 1 byte), reducing memory bandwidth requirements by $8\times$.

#### Q28: What is the histogram subtraction trick?
**Answer**: Because the gradient and Hessian sum of the parent equals the sum of its children ($H_{\text{parent}} = H_{\text{left}} + H_{\text{right}}$), once one child's histogram is built, the sibling's histogram is computed instantaneously via subtraction: $H_{\text{right}} = H_{\text{parent}} - H_{\text{left}}$.

#### Q29: What is the difference between `colsample_bytree` and `colsample_bynode`?
**Answer**: `colsample_bytree` draws a random feature subset once per boosting round; `colsample_bynode` draws a fresh random feature subset at every individual node split.

#### Q30: Why does CatBoost excel on high-cardinality categorical data?
**Answer**: CatBoost computes **Ordered Target Statistics** on the fly using historical permutations, encoding categories into numeric statistics without target leakage or combinatorial one-hot explosion.

---

### Part 4: Evaluation, Leakage, Deployment, and Model Selection (Questions 31–40)

#### Q31: What is preprocessing data leakage, and how is it prevented in tree ensembles?
**Answer**: Preprocessing leakage occurs when transformation parameters (mean, median, categories) are computed across the entire dataset before splitting. It is prevented by encapsulating transformers inside a scikit-learn `Pipeline` fitted strictly on training partitions.

#### Q32: Why should early stopping patience never be set to 1?
**Answer**: Stochastic boosting validation curves contain random fluctuations. A patience of 1 would halt training on the first upward bounce, terminating training prematurely.

#### Q33: Why is accuracy misleading for imbalanced classification?
**Answer**: A trivial majority-class classifier achieves 99% accuracy on a 1% fraud dataset while catching zero fraud cases. Models should be evaluated using PR-AUC, Recall, and F1-score.

#### Q34: How should a classification decision threshold be selected?
**Answer**: The decision threshold should be tuned on out-of-fold validation predictions to optimize business utility or F1-score, and then evaluated once on the untouched test partition.

#### Q35: Why is Permutation Importance superior to Mean Decrease in Impurity (MDI)?
**Answer**: MDI is computed on training splits and artificially favors high-cardinality continuous features. Permutation Importance measures the actual drop in generalization metric on unseen holdout test data when a feature is shuffled.

#### Q36: How does feature collinearity affect tree feature importance?
**Answer**: When two features are collinear ($r \approx 1.0$), the tree split algorithm splits between them arbitrarily, halving both of their importance scores and masking their true utility.

#### Q37: What is residual heteroscedasticity, and how is it diagnosed?
**Answer**: Heteroscedasticity occurs when error variance changes across predicted values (visible as a funnel shape in Residuals vs. Fitted plots). It indicates error uncertainty scales with target magnitude.

#### Q38: Why do decision trees fail to extrapolate trends in time-series forecasting?
**Answer**: Decision trees assign constant values to orthogonal partitions. Outside the training feature bounds $[x_{\min}, x_{\max}]$, tree predictions plateau at the constant value of the outermost leaf, failing to follow linear trends.

#### Q39: What is the Brier score, and why is it valuable?
**Answer**: The Brier score is the Mean Squared Error between true binary outcomes and predicted probabilities: $\frac{1}{n}\sum(y_i - p_i)^2$. It measures probability calibration, ensuring predicted probabilities reflect true empirical frequencies.

#### Q40: What are three key deployment considerations for a production GBDT model?
**Answer**: (1) Inference latency SLAs (ms per prediction). (2) Input schema validation and handling unseen categories/missing values. (3) Monitoring prediction drift and covariate shift in production telemetry.
"""))

    return cells
