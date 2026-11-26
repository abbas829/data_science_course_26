"""
part14_exercises_and_solutions.py
Section 23 for Week 10 Day 68:
- 50 Comprehensive Exercises (1-15 Beginner, 16-35 Intermediate, 36-50 Advanced)
- Separate Full Solutions Section with Mathematical Explanations and Code
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 23: EXERCISES (QUESTIONS ONLY)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 23 — Comprehensive Exercises: 50 Mastery Problems

This section presents **50 practice problems** spanning beginner foundations, intermediate mechanics, and advanced algorithmic engineering.

Complete all questions first before consulting the **Separate Solutions Section** that follows.

---

### Level 1: Beginner Foundations (Exercises 1–15)

1. **Additive Model Form**: Write out the mathematical formula for a Gradient Boosted ensemble of $M$ trees with learning rate $\eta$ and baseline $F_0(x)$.
2. **Sequential vs. Parallel**: In two concise sentences, explain why Random Forests can be trained across 16 CPU cores simultaneously, while Gradient Boosting trees cannot.
3. **Squared-Error Negative Gradient**: For $L(y, F) = \frac{1}{2}(y - F)^2$, prove that $-\frac{\partial L}{\partial F} = y - F$.
4. **Initial Prediction Under Squared Error**: Given training responses $y = [10, 20, 30, 40]$, calculate the optimal constant baseline prediction $F_0$.
5. **Initial Prediction Under Absolute Error**: Given training responses $y = [10, 20, 25, 40, 100]$, calculate the optimal constant baseline prediction $F_0$.
6. **Negative Gradient Calculation**: If sample $i$ has true target $y_i = 15.0$ and current prediction $F_{m-1}(x_i) = 11.0$, what is the negative gradient under squared-error loss?
7. **Absolute Error Pseudo-Residual**: For the sample in Exercise 6, what is its negative gradient under absolute-error loss ($L_1$)?
8. **Binary Classification Probability**: If a binary boosting model outputs a raw log-odds score of $F(x) = +1.386$, compute the estimated probability $p(x) = \sigma(F(x))$.
9. **Binary Log-Loss Pseudo-Residual**: If an observation has true label $y = 1$ and current probability $p = 0.80$, compute its negative gradient (pseudo-residual).
10. **Shrinkage Update**: If $F_0(x_i) = 5.0$, a shallow tree predicts $h_1(x_i) = +2.0$, and $\eta = 0.1$, compute the updated prediction $F_1(x_i)$.
11. **Estimator Count vs. Capacity**: Explain why increasing `n_estimators` from 100 to 1,000 increases model capacity in GBDT, whereas doing so in a Random Forest does not.
12. **Decision Stump Interaction Order**: What is the maximum order of feature interactions that can be captured by an ensemble of decision stumps (`max_depth=1`)?
13. **Subsampling Replacement**: In scikit-learn's `GradientBoostingRegressor`, does `subsample=0.8` sample rows *with* or *without* replacement?
14. **Metric Sensitivity**: Explain why evaluating an absolute-error ($L_1$) boosting model using RMSE will yield sub-optimal perceived performance compared to evaluating with MAE.
15. **Default Loss Parameters**: In modern scikit-learn, what are the exact string arguments for squared-error loss and binary log-loss in GBR and GBC?

---

### Level 2: Intermediate Engineering (Exercises 16–35)

16. **Huber Loss Geometry**: State the mathematical formula for Huber loss $L_\delta(r)$ and explain how the parameter $\delta$ transitions the loss between quadratic and linear regimes.
17. **Quantile Loss Asymmetry**: For quantile level $q = 0.90$, what is the loss penalty incurred if true target is $y = 100$ and prediction is $F = 80$? What is the penalty if $y = 80$ and $F = 100$?
18. **Quantile Crossing Phenomenon**: Explain what "quantile crossing" means when training independent quantile boosting models for $q=0.10$ and $q=0.90$.
19. **Log-Odds Newton Update**: State the second-order Newton-Raphson approximation formula used to compute terminal leaf values $\gamma_{jm}$ in binary classification boosting.
20. **Depth vs. Variance**: In Gradient Boosting, why does setting `max_depth=10` typically lead to rapid overfitting compared to setting `max_depth=3`?
21. **Stochastic Boosting Regularization**: How does stochastic subsampling ($f = 0.7$) reduce prediction variance across boosting stages?
22. **Early Stopping Criteria**: Explain the mathematical stopping condition governed by `n_iter_no_change` and `tol` in scikit-learn.
23. **Validation Sequestering**: Why must the validation data used for early stopping never be combined with the training data to calculate final leaf values?
24. **Histogram Binning Efficiency**: Explain how discretizing continuous features into 256 bins reduces split-finding time from $O(n \log n)$ to $O(n_{\text{bins}})$.
25. **Missing Value Routing**: How does `HistGradientBoostingRegressor` natively handle `np.nan` values during tree splitting without prior imputation?
26. **MDI vs. Permutation Importance**: Why is Mean Decrease in Impurity (MDI) biased toward continuous features with high cardinality?
27. **Collinear Features in Permutation Importance**: If two informative features are collinear ($r = 0.98$), what happens to their respective permutation importance scores?
28. **Partial Dependence Limitations**: What critical assumption is violated when computing Partial Dependence Plots for features with strong pairwise interactions?
29. **Preprocessing Leakage in Pipelines**: Why will calling `StandardScaler().fit_transform(X)` before cross-validation inflate cross-validation performance?
30. **Decision Threshold Shift**: On an imbalanced fraud dataset (2% positive), why does lowering the classification threshold from 0.50 to 0.15 increase recall?
31. **Brier Score Formulation**: Write the mathematical formula for the Brier score and explain why it evaluates probability calibration.
32. **Dense vs. Sparse Compatibility**: Why does passing a scipy sparse matrix to certain GBDT configurations raise an error or degrade performance?
33. **Learning Rate vs. Estimator Invariance**: If an engineer cuts `learning_rate` in half (from $0.10$ to $0.05$), approximately how should `n_estimators` be adjusted?
34. **Heteroscedastic Residual Diagnostic**: If a Residuals vs. Fitted plot displays a funnel shape opening to the right, what does this indicate about error variance?
35. **Model Rollback**: Explain why an early stopping loop must truncate the ensemble back to the iteration with minimum validation error rather than returning the final stage.

---

### Level 3: Advanced Optimization & Implementation (Exercises 36–50)

36. **Custom Huber Pseudo-Residual**: Write a vectorized Python function `compute_huber_pseudo_residual(y, F, delta)` that returns the exact negative gradient vector.
37. **Custom Quantile Pseudo-Residual**: Write a vectorized Python function `compute_quantile_pseudo_residual(y, F, q)` that returns the pinball negative gradient vector.
38. **Initial Median Constant Proof**: Prove mathematically that the constant $c$ that minimizes $\sum_{i=1}^n |y_i - c|$ is the median of $\{y_i\}$.
39. **First-Principles Boosting Loop**: In 15 lines of Python, write a loop that trains 20 boosting stumps on 1D residuals and updates predictions with $\eta = 0.1$.
40. **Staged Inference Complexity**: What is the computational complexity of computing `staged_predict()` up to stage $M$ on $n_{\text{test}}$ samples?
41. **Exponential Loss Equivalence**: Show that Gradient Boosting with exponential loss $L(y, F) = e^{-y F}$ (where $y \in \{-1, +1\}$) is equivalent to AdaBoost.
42. **Monotonicity Constraints in GBDT**: Explain how monotonic constraints can be enforced on individual features in tree splits (e.g., house price must not decrease as sqft increases).
43. **Interaction Constraints**: How can tree split finders be constrained to prevent interaction terms between specified pairs of features?
44. **Hessian in Squared Error**: For squared error $L = \frac{1}{2}(y - F)^2$, compute the second derivative (Hessian) $\frac{\partial^2 L}{\partial F^2}$.
45. **Second-Order Taylor Expansion**: Write the second-order Taylor approximation of loss $L(y, F_{m-1} + h)$ used by modern gradient boosters (e.g., XGBoost).
46. **Class Weighting via Hessian**: In imbalanced binary boosting, how can sample weights $w_i$ be mathematically incorporated into the leaf update $\gamma_{jm}$?
47. **Leakage Audit Script**: Write a Python function that inspects a scikit-learn `Pipeline` and asserts that all transformers precede the final estimator.
48. **Quantile Coverage Verification**: Write a Python function `check_quantile_coverage(y_true, y_pred_q, q)` that verifies whether the empirical fraction of observations below the prediction matches $q \pm 0.03$.
49. **Cost-Sensitive Loss Formulation**: Formulate a custom asymmetric loss function where false negatives cost $10\times$ more than false positives.
50. **High-Throughput Profiling**: Explain the hardware memory and cache differences between iterating over row-major floating-point matrices versus column-major binned `uint8` histograms.
"""))

    # -------------------------------------------------------------------------
    # SECTION 23: SEPARATE SOLUTIONS SECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

# Section 23 — Complete Solutions to Exercises 1–50

### Solutions: Level 1 (Beginner Foundations)

**Solution 1**:
$$F_M(x) = F_0(x) + \sum_{m=1}^{M} \eta h_m(x)$$
where $F_0(x)$ is the optimal baseline constant, $h_m(x)$ is the weak learner at stage $m$, and $\eta \in (0, 1]$ is the shrinkage factor.

**Solution 2**:
Random Forests train trees independently on separate bootstrap subsets, allowing embarrassingly parallel execution across CPU cores. In contrast, Gradient Boosting is inherently sequential: each tree $h_m(x)$ strictly requires the residuals $y - F_{m-1}(x)$ generated by the immediately preceding model.

**Solution 3**:
Using the chain rule: $\frac{\partial}{\partial F} \left[\frac{1}{2}(y - F)^2\right] = -(y - F) = F - y$. Negating yields $-\frac{\partial L}{\partial F} = -(F - y) = y - F$.

**Solution 4**:
Under squared-error loss, $F_0 = \bar{y} = \frac{10 + 20 + 30 + 40}{4} = 25.0$.

**Solution 5**:
Under absolute-error loss, $F_0 = \text{Median}(y) = 25.0$ (the middle value of the sorted sequence).

**Solution 6**:
$r_i = y_i - F_{m-1}(x_i) = 15.0 - 11.0 = +4.0$.

**Solution 7**:
For absolute error, $r_i = \text{sign}(y_i - F_{m-1}(x_i)) = \text{sign}(15.0 - 11.0) = \text{sign}(+4.0) = +1.0$.

**Solution 8**:
$p(x) = \frac{1}{1 + e^{-1.386}} = \frac{1}{1 + 0.25007} \approx 0.800$.

**Solution 9**:
$r_i = y_i - p_i = 1 - 0.80 = +0.20$.

**Solution 10**:
$F_1(x_i) = F_0(x_i) + \eta h_1(x_i) = 5.0 + (0.1 \times 2.0) = 5.2$.

**Solution 11**:
Random Forests average independent trees; adding trees reduces variance asymptotically to $\rho \sigma^2$, plateauing without expanding hypothesis capacity. In GBDT, adding trees adds new functional terms to an unconstrained sum, continually carving the hypothesis space and eventually memorizing training noise.

**Solution 12**:
A decision stump splits on a single feature, so the maximum interaction order is 1 (purely additive main effects, zero pairwise interactions).

**Solution 13**:
Without replacement.

**Solution 14**:
A model trained with $L_1$ loss optimizes the conditional median to minimize absolute deviations. Evaluating it with RMSE penalizes occasional large residual deviations quadratically, masking the fact that the median-optimizing model achieved minimal MAE.

**Solution 15**:
For regression: `'squared_error'`. For classification: `'log_loss'`.

---

### Solutions: Level 2 (Intermediate Engineering)

**Solution 16**:
$$L_\delta(r) = \begin{cases} \frac{1}{2}r^2 & |r| \le \delta \\ \delta(|r| - \frac{1}{2}\delta) & |r| > \delta \end{cases}$$
The parameter $\delta$ is the threshold: errors smaller than $\delta$ are penalized quadratically (smooth descent), while errors larger than $\delta$ are penalized linearly (clipping extreme outlier gradients to $\pm \delta$).

**Solution 17**:
For $q = 0.90$:
- When $y = 100, F = 80$: $y \ge F$ (underprediction), penalty is $q(y - F) = 0.90 \times (100 - 80) = 18.0$.
- When $y = 80, F = 100$: $y < F$ (overprediction), penalty is $(1 - q)(F - y) = 0.10 \times (100 - 80) = 2.0$.

**Solution 18**:
Quantile crossing occurs when independently trained models produce $\hat{y}_{q=0.10}(x) > \hat{y}_{q=0.90}(x)$ for an unseen test point $x$, violating the mathematical axiom of cumulative distribution functions ($F_Y(y)$ must be monotonic non-decreasing).

**Solution 19**:
$$\gamma_{jm} \approx \frac{\sum_{x_i \in R_{jm}} (y_i - p_i)}{\sum_{x_i \in R_{jm}} p_i (1 - p_i)}$$

**Solution 20**:
A tree of depth 10 has up to $2^{10} = 1024$ leaves. In an additive boosting loop, such high capacity allows early trees to isolate tiny clusters of training noise, destroying the smooth bias-reduction property of weak learners.

**Solution 21**:
By sampling $70\%$ of rows without replacement at each stage, the residual target vector varies between iterations. This injects stochasticity into tree split selection, decorrelating consecutive trees and reducing ensemble variance.

**Solution 22**:
Training terminates when the validation loss fails to decrease by at least `tol` for `n_iter_no_change` consecutive boosting stages:
$$\text{ValLoss}_m > \min_{k \le m} \text{ValLoss}_k - \text{tol} \quad \text{for } P \text{ consecutive stages}$$

**Solution 23**:
Using validation data to fit leaf values or tree splits causes data leakage, artificially depressing the validation loss and rendering it useless as an independent monitor of overfitting.

**Solution 24**:
Exact splitting requires sorting $n$ continuous values ($O(n \log n)$). Histogram binning assigns values to 256 discrete bins once. Split finding then evaluates only 255 discrete thresholds, requiring $O(n_{\text{bins}})$ operations regardless of $n$.

**Solution 25**:
`HistGradientBoostingRegressor` reserves a dedicated 256th bin for `NaN`. During split evaluation, it tests sending missing values to the left child and to the right child, choosing the direction that maximizes gain.

**Solution 26**:
MDI counts how often a feature is chosen for splits. Continuous features with thousands of unique values provide many more candidate split thresholds than binary features, giving them an unfair structural advantage in impurity reduction.

**Solution 27**:
When two features are collinear, both provide nearly identical split gain. Tree algorithms arbitrarily pick one or split across them intermittently, dividing their permutation importance and making both appear less critical than they actually are.

**Solution 28**:
Partial Dependence assumes feature independence: $p(x_S, x_C) = p(x_S)p(x_C)$. If features interact strongly or correlate, PDP evaluates predictions on physically impossible synthetic data points (e.g., 500 sqft house with 8 bedrooms).

**Solution 29**:
Fitting `StandardScaler` on the entire dataset incorporates the mean and variance of the validation folds into the training features, leaking future distribution information into the training phase.

**Solution 30**:
Lowering the threshold from 0.50 to 0.15 classifies any sample with $P(\text{Fraud}) \ge 0.15$ as positive. This casts a wider net, capturing more true fraud cases (higher recall) at the cost of more false alarms (lower precision).

**Solution 31**:
$$\text{Brier Score} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{p}_i)^2$$
It measures the Mean Squared Error between true binary outcomes and predicted probabilities, rewarding accurate probability calibration.

**Solution 32**:
Certain Cython GBDT routines in scikit-learn require contiguous dense C-ordered memory arrays (`float64`). Passing sparse matrices requires on-the-fly dense conversions or unsupported code paths.

**Solution 33**:
Because effective model complexity is proportional to $\eta \times M$, halving $\eta$ requires approximately doubling $M$ (e.g., from 100 to 200 trees) to achieve equivalent convergence.

**Solution 34**:
Heteroscedasticity: error variance increases with the magnitude of the target. This indicates the model has much higher uncertainty on high-value predictions, often remedied by predicting $\ln(y)$.

**Solution 35**:
Early stopping triggers after $P$ iterations of *no improvement*. Thus, the model at the halt point has added $P$ degraded, overfitted trees. Rollback restores the ensemble to its peak validation checkpoint $m^*$.

---

### Solutions: Level 3 (Advanced Optimization & Implementation)

**Solution 36**:
```python
def compute_huber_pseudo_residual(y: np.ndarray, F: np.ndarray, delta: float = 1.0) -> np.ndarray:
    diff = y - F
    abs_diff = np.abs(diff)
    return np.where(abs_diff <= delta, diff, delta * np.sign(diff))
```

**Solution 37**:
```python
def compute_quantile_pseudo_residual(y: np.ndarray, F: np.ndarray, q: float = 0.5) -> np.ndarray:
    diff = y - F
    return np.where(diff >= 0, q, q - 1.0)
```

**Solution 38**:
Let $f(c) = \sum_{i=1}^n |y_i - c|$. The subgradient is $\frac{\partial f}{\partial c} = \sum_{i=1}^n -\text{sign}(y_i - c) = \sum_{y_i < c} 1 - \sum_{y_i > c} 1$. Setting this to zero requires the number of points below $c$ to equal the number of points above $c$, which defines the empirical median.

**Solution 39**:
```python
F_pred = np.full_like(y_train, np.mean(y_train), dtype=float)
for _ in range(20):
    res = y_train - F_pred
    stump = DecisionTreeRegressor(max_depth=1).fit(X_train, res)
    F_pred += 0.1 * stump.predict(X_train)
```

**Solution 40**:
$O(M \cdot n_{\text{test}} \cdot d)$, where $M$ is the number of trees, $n_{\text{test}}$ is the test sample count, and $d$ is the tree depth.

**Solution 41**:
For exponential loss $L(y, F) = e^{-y F}$, the negative gradient is $r_i = y_i e^{-y_i F(x_i)}$. Weighting each sample by $w_i = e^{-y_i F(x_i)}$ and fitting a weak learner to minimize weighted classification error is mathematically identical to the sample-weight update in discrete AdaBoost.

**Solution 42**:
During split finding, candidate splits that would produce leaf values violating the monotonic constraint ($\gamma_{\text{right}} < \gamma_{\text{left}}$ for positive monotonicity) are rejected or clipped.

**Solution 43**:
By enforcing interaction constraints: if tree branch $A$ splits on feature $j$, downstream child nodes are restricted from splitting on feature $k$.

**Solution 44**:
$\frac{\partial^2 L}{\partial F^2} = \frac{\partial}{\partial F}[F - y] = 1.0$.

**Solution 45**:
$$L(y, F_{m-1} + h) \approx \sum_{i=1}^n \left[ L(y_i, F_{m-1}(x_i)) + g_i h(x_i) + \frac{1}{2} h_i h^2(x_i) \right]$$
where $g_i = \frac{\partial L}{\partial F}$ and $h_i = \frac{\partial^2 L}{\partial F^2}$.

**Solution 46**:
$$\gamma_{jm} = \frac{\sum_{i \in R_{jm}} w_i (y_i - p_i)}{\sum_{i \in R_{jm}} w_i p_i (1 - p_i)}$$

**Solution 47**:
```python
def audit_pipeline_leakage(pipe: Pipeline) -> bool:
    for name, step in pipe.steps[:-1]:
        assert not hasattr(step, "predict"), f"Predictive estimator found before final step: {name}"
    return True
```

**Solution 48**:
```python
def check_quantile_coverage(y_true: np.ndarray, y_pred_q: np.ndarray, q: float) -> bool:
    empirical_coverage = np.mean(y_true <= y_pred_q)
    return abs(empirical_coverage - q) <= 0.03
```

**Solution 49**:
$$L(y, F) = \begin{cases} 10.0 \cdot \ln(1 + e^{-F}) & \text{if } y = 1 \text{ (False Negative penalty)} \\ 1.0 \cdot \ln(1 + e^F) & \text{if } y = 0 \text{ (False Positive penalty)} \end{cases}$$

**Solution 50**:
Iterating over arbitrary row-major 64-bit float matrices incurs severe CPU cache misses because continuous values require random memory indirection. In contrast, 8-bit histograms allow compact cache-line fitting (64 bins per cache line), vectorizing bin accumulation via SIMD hardware instructions.
"""))

    return cells
