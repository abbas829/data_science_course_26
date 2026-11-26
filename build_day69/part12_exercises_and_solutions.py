"""
part12_exercises_and_solutions.py
Section 20: Fifty Hands-On Exercises in 5 Groups + Separate Solutions Section
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION 20: 50 HANDS-ON EXERCISES (QUESTIONS ONLY)
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section 20 — Fifty Hands-On Exercises

This section presents **50 comprehensive practice problems** organized into five thematic mastery groups:
- **Group A**: Mathematical Foundations (Exercises 1–10)
- **Group B**: Python Implementation (Exercises 11–20)
- **Group C**: Model Training & Hyperparameters (Exercises 21–30)
- **Group D**: Evaluation, Leakage & Diagnostics (Exercises 31–40)
- **Group E**: Advanced Engineering & Production (Exercises 41–50)

Attempt all problems independently before consulting the **Separate Solutions Section** that follows.

---

### Group A — Mathematical Foundations (Exercises 1–10)

1. **Squared-Error Gradient**: For $l(y, \hat{y}) = \frac{1}{2}(y - \hat{y})^2$, derive the first derivative $g = \frac{\partial l}{\partial \hat{y}}$ and explain its sign when $\hat{y} > y$.
2. **Squared-Error Hessian**: Derive the second derivative $h = \frac{\partial^2 l}{\partial \hat{y}^2}$ for squared-error loss and explain why it is constant everywhere.
3. **Logistic Loss First Derivative**: For binary logistic loss $l(y, \hat{y}) = -[y \ln p + (1-y)\ln(1-p)]$ where $p = \sigma(\hat{y})$, prove that $g = p - y$.
4. **Logistic Loss Curvature**: Prove that the second derivative of binary logistic loss with respect to raw log-odds $\hat{y}$ is $h = p(1 - p)$.
5. **Taylor Expansion Interpretation**: Write the second-order Taylor polynomial approximation of $l(y, \hat{y} + f(x))$ and identify which term is dropped as a constant during tree optimization.
6. **Optimal Leaf Weight Derivation**: Differentiate $\sum_{j=1}^T [G_j w_j + \frac{1}{2}(H_j + \lambda) w_j^2] + \gamma T$ with respect to $w_j$ and derive the stationary point $w_j^*$.
7. **L2 Shrinkage Calculation**: If $G = -6.0$ and $H = 2.0$, compute $w^*$ for $\lambda = 0.0$, $\lambda = 1.0$, and $\lambda = 4.0$.
8. **Split Gain Formula**: Write the regularized split gain equation and identify the physical role of $\gamma$.
9. **L1 Soft-Thresholding**: State the soft-thresholding function $S(G, \alpha)$ and calculate its value for $G = 1.2$ with $\alpha = 2.0$.
10. **Zero-Weight Sparsity Condition**: Under what exact mathematical condition on $G_j$ and $\alpha$ does an L1-regularized leaf weight become exactly $w_j^* = 0.00$?

---

### Group B — Python Implementation (Exercises 11–20)

11. **Vectorized Squared-Error Gradients**: Write a Python function `se_grad(y, y_hat)` returning the first-order gradient array.
12. **Vectorized Squared-Error Hessians**: Write a Python function `se_hess(y, y_hat)` returning an array of ones matching `y_hat`.
13. **Branch-Stable Sigmoid**: Write a vectorized function `stable_sigmoid(z)` that handles $z = -1500$ without floating-point overflow.
14. **Logistic Gradient Function**: Write a Python function `log_grad(y, raw_scores)` using your stable sigmoid function.
15. **Logistic Hessian Function**: Write a Python function `log_hess(y, raw_scores)` returning $p(1 - p)$.
16. **Optimal Weight Calculator**: Implement `calc_leaf_weight(G, H, reg_lambda)` with an assertion that $H + \lambda > 0$.
17. **Split Gain Calculator**: Implement `calc_gain(G_L, H_L, G_R, H_R, reg_lambda, gamma)` returning float gain.
18. **Soft-Thresholding Operator**: Write a Python function `soft_thresh(G, alpha)` using `np.sign` and `np.maximum`.
19. **Elastic Net Leaf Weight**: Combine L1 and L2 into a single Python function `calc_elastic_weight(G, H, reg_lambda, reg_alpha)`.
20. **Unit Test Suite**: Write an assertion-based test suite verifying that `calc_gain` returns $0.0$ for an uninformative split where $G_L/H_L = G_R/H_R$.

---

### Group C — Model Training & Hyperparameters (Exercises 21–30)

21. **Depth vs. Estimators**: Explain why increasing `n_estimators` from 100 to 1,000 can cause overfitting in GBDT, whereas doing so in a Random Forest does not.
22. **Learning Rate & Estimator Budget**: If an engineer reduces `learning_rate` from $0.10$ to $0.02$, approximately how should `n_estimators` be adjusted to maintain equal capacity?
23. **Minimum Child Weight Meaning**: Explain why `min_child_weight=10.0` in XGBoost binary classification requires significantly more than 10 samples in a leaf.
24. **Gamma as Pre-Pruning**: Explain how setting $\gamma = 5.0$ acts as tree pre-pruning during split finding.
25. **Native Missing Routing**: Describe the two candidate paths evaluated for missing values during split finding in modern boosting engines.
26. **Row Subsampling Fraction**: What is the difference between `subsample=0.8` in GBDT and bootstrap sampling in Random Forest?
27. **Column Subsampling Levels**: Contrast `colsample_bytree` with `colsample_bynode`.
28. **Histogram Binning Scalability**: Explain why binning continuous features into 256 bins reduces node split evaluation from $O(n \log n)$ to $O(n_{\text{bins}})$.
29. **Histogram Subtraction Trick**: Write the mathematical formula for computing a sibling node's histogram from the parent and child histograms.
30. **Early Stopping Patience**: Why is a patience window (`n_iter_no_change > 1`) necessary when monitoring validation loss in stochastic boosting?

---

### Group D — Evaluation, Leakage & Diagnostics (Exercises 31–40)

31. **Leakage-Safe Imputation**: Why must `SimpleImputer` be fitted strictly on the training partition rather than the full dataset?
32. **Test-Set Early Stopping Leakage**: Explain the flaw in passing the final holdout test set as the `eval_set` for early stopping.
33. **Model Rollback**: Explain why an early stopping loop must restore the model weights from checkpoint $m^*$ rather than keeping the final stage.
34. **Accuracy Pitfall in Imbalance**: Why is 98% accuracy deceptive on a dataset where the positive minority class accounts for 2% of instances?
35. **Precision-Recall Trade-off**: Explain how lowering the decision threshold from 0.50 to 0.20 affects Precision and Recall on an imbalanced dataset.
36. **Brier Score Metric**: Write the formula for the Brier score and explain what property of probabilistic predictions it evaluates.
37. **Residual Heteroscedasticity**: What does a funnel shape opening to the right in a Residuals vs. Fitted plot indicate about model error?
38. **MDI High-Cardinality Bias**: Why does Mean Decrease in Impurity (MDI) unfairly favor high-cardinality continuous features over binary features?
39. **Permutation Importance Advantage**: Why is Permutation Importance evaluated on a holdout test partition superior to training-set MDI?
40. **Collinear Feature Distortion**: What happens to the permutation importance scores of two features that have a correlation of $r = 0.99$?

---

### Group E — Advanced Problem Solving (Exercises 41–50)

41. **Leaf-Wise vs. Level-Wise Growth**: Compare the tree-growth strategy of LightGBM (leaf-wise) with classical GBDT (level-wise).
42. **CatBoost Ordered Boosting**: Explain how CatBoost's ordered boosting mechanism eliminates target leakage in gradient evaluation.
43. **Oblivious Trees Structure**: What is an oblivious (symmetric) decision tree, and why does it offer rapid inference speed?
44. **GOSS Sampling in LightGBM**: How does Gradient-Based One-Side Sampling preserve instances with large gradients while downsampling small gradients?
45. **Exclusive Feature Bundling (EFB)**: Explain how EFB bundles sparse mutually exclusive features to reduce dimensionality.
46. **Tree Extrapolation Failure**: Explain why tree-based boosting models cannot extrapolate linear trends outside the feature bounds seen in training.
47. **Nested Cross-Validation**: When is nested cross-validation strictly necessary in enterprise model selection?
48. **Monotonicity Constraints**: How do monotonicity constraints in boosted trees enforce domain business rules (e.g., price must not decrease as size increases)?
49. **Inference Latency Optimization**: List three concrete engineering strategies to reduce inference latency for a production GBDT model.
50. **Algorithm Selection Decision**: For a dataset with 500,000 rows, 40 high-cardinality categorical features, and strict 10ms latency SLAs, which boosting library would you select and why?
"""))

    # -------------------------------------------------------------------------
    # SECTION 20: COMPLETE SOLUTIONS SECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""---

# Section 20 — Complete Solutions to Exercises 1–50

### Solutions: Group A (Mathematical Foundations)

**Solution 1**:
$\frac{\partial}{\partial \hat{y}} \left[ \frac{1}{2}(y - \hat{y})^2 \right] = -(y - \hat{y}) = \hat{y} - y$. When $\hat{y} > y$ (overpredicting), $g > 0$. Taking a step in the negative gradient direction ($-g < 0$) pushes the prediction downward toward $y$.

**Solution 2**:
$h = \frac{\partial g}{\partial \hat{y}} = \frac{\partial}{\partial \hat{y}}(\hat{y} - y) = 1$. It is constant because the squared-error loss is an exact quadratic with constant second derivative everywhere.

**Solution 3**:
Using the chain rule: $g = \frac{\partial l}{\partial p} \frac{\partial p}{\partial \hat{y}} = \left[ -\frac{y}{p} + \frac{1-y}{1-p} \right] [p(1-p)] = -y(1-p) + (1-y)p = p - y$.

**Solution 4**:
$h = \frac{\partial g}{\partial \hat{y}} = \frac{\partial}{\partial \hat{y}}(p - y) = \frac{\partial p}{\partial \hat{y}} = p(1-p)$.

**Solution 5**:
$l(y, \hat{y} + f(x)) \approx l(y, \hat{y}) + g f(x) + \frac{1}{2}h f(x)^2$. The zeroth-order term $l(y, \hat{y})$ is constant with respect to $f(x)$ and is dropped.

**Solution 6**:
$\frac{\partial \text{Obj}}{\partial w_j} = G_j + (H_j + \lambda) w_j = 0 \implies (H_j + \lambda) w_j = -G_j \implies w_j^* = -\frac{G_j}{H_j + \lambda}$.

**Solution 7**:
- $\lambda = 0.0 \implies w^* = -(-6.0) / (2.0 + 0) = +3.00$.
- $\lambda = 1.0 \implies w^* = -(-6.0) / (2.0 + 1) = +2.00$.
- $\lambda = 4.0 \implies w^* = -(-6.0) / (2.0 + 4) = +1.00$.

**Solution 8**:
$\text{Gain} = \frac{1}{2} \left[ \frac{G_L^2}{H_L + \lambda} + \frac{G_R^2}{H_R + \lambda} - \frac{G^2}{H + \lambda} \right] - \gamma$. The parameter $\gamma$ is the complexity cost of introducing an additional leaf; splits are rejected if raw gain $\le \gamma$.

**Solution 9**:
$S(G, \alpha) = \text{sign}(G) \max(|G| - \alpha, 0)$. For $G = 1.2$ and $\alpha = 2.0$, $|G| \le \alpha \implies S(1.2, 2.0) = 0.0$.

**Solution 10**:
When the absolute gradient magnitude in leaf $j$ is less than or equal to the L1 penalty: $|G_j| \le \alpha$.

---

### Solutions: Group B (Python Implementation)

**Solution 11**:
```python
def se_grad(y, y_hat):
    return y_hat - y
```

**Solution 12**:
```python
def se_hess(y, y_hat):
    return np.ones_like(y_hat, dtype=float)
```

**Solution 13**:
```python
def stable_sigmoid(z):
    z = np.asarray(z, dtype=float)
    pos = z >= 0
    res = np.empty_like(z)
    res[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    exp_neg = np.exp(z[~pos])
    res[~pos] = exp_neg / (1.0 + exp_neg)
    return res
```

**Solution 14**:
```python
def log_grad(y, raw_scores):
    return stable_sigmoid(raw_scores) - y
```

**Solution 15**:
```python
def log_hess(y, raw_scores):
    p = stable_sigmoid(raw_scores)
    return p * (1.0 - p)
```

**Solution 16**:
```python
def calc_leaf_weight(G, H, reg_lambda=1.0):
    denom = H + reg_lambda
    assert denom > 0, "Denominator must be strictly positive"
    return -G / denom
```

**Solution 17**:
```python
def calc_gain(G_L, H_L, G_R, H_R, reg_lambda=1.0, gamma=0.0):
    denom_L = H_L + reg_lambda
    denom_R = H_R + reg_lambda
    denom_P = H_L + H_R + reg_lambda
    return 0.5 * ((G_L**2)/denom_L + (G_R**2)/denom_R - ((G_L + G_R)**2)/denom_P) - gamma
```

**Solution 18**:
```python
def soft_thresh(G, alpha):
    return np.sign(G) * np.maximum(np.abs(G) - alpha, 0.0)
```

**Solution 19**:
```python
def calc_elastic_weight(G, H, reg_lambda=1.0, reg_alpha=0.0):
    return -soft_thresh(G, reg_alpha) / (H + reg_lambda)
```

**Solution 20**:
```python
# Uninformative split: identical gradient-to-Hessian density in both children
g_uninf = calc_gain(G_L=2.0, H_L=4.0, G_R=2.0, H_R=4.0, reg_lambda=0.0, gamma=0.0)
assert np.isclose(g_uninf, 0.0), f"Expected 0.0 gain, got {g_uninf}"
```

---

### Solutions: Group C (Model Training & Hyperparameters)

**Solution 21**:
Random Forests average independent low-bias trees, reducing variance asymptotically toward a plateau. GBDT adds trees sequentially to fit residuals; unbounded trees will eventually memorize observation noise.

**Solution 22**:
Because effective complexity scales with $\eta \times M$, reducing $\eta$ by $5\times$ requires approximately multiplying $M$ by $5\times$ (from 100 to $\approx 500$) with early stopping.

**Solution 23**:
In logistic loss, $h_i = p_i(1-p_i) \le 0.25$. If observations have confident probabilities (e.g. $p=0.95, h=0.0475$), achieving a Hessian sum of $10.0$ requires $> 200$ samples!

**Solution 24**:
A node will only be partitioned if the raw score improvement exceeds $\gamma$. If raw gain $\le \gamma$, splitting halts immediately, acting as pre-pruning.

**Solution 25**:
1. Route all missing instances to the left child and compute split gain.
2. Route all missing instances to the right child and compute split gain.
Choose the threshold and direction yielding the higher gain.

**Solution 26**:
In GBDT, `subsample=0.8` samples $80\%$ of rows **without replacement** at each stage. Random Forest draws $100\%$ size bootstrap samples **with replacement**, yielding $\approx 63.2\%$ unique rows.

**Solution 27**:
`colsample_bytree` chooses a random feature subset once per boosting round. `colsample_bynode` samples a fresh feature subset at every individual split node.

**Solution 28**:
Exact split finding sorts all continuous values ($O(n \log n)$). Discrete histogram binning pre-assigns values to 256 bins once ($O(n)$); split finding evaluates only 255 thresholds ($O(256)$) regardless of $n$.

**Solution 29**:
$$H_{\text{sibling}} = H_{\text{parent}} - H_{\text{child}}$$

**Solution 30**:
Stochastic boosting validation curves have local fluctuations. Patience prevents premature stopping during temporary plateaus.

---

### Solutions: Group D (Evaluation, Leakage & Diagnostics)

**Solution 31**:
Imputing before splitting incorporates test set mean/median values into the training features, leaking out-of-sample distribution parameters.

**Solution 32**:
Passing the test set to `eval_set` allows the test set to govern when training halts, making the test set part of model selection.

**Solution 33**:
Early stopping triggers after $P$ iterations of no improvement. Thus, the model at termination has added $P$ overfitted tail trees; rollback restores the ensemble to checkpoint $m^*$.

**Solution 34**:
A trivial model predicting the majority class for 100% of samples achieves 98% accuracy while catching 0% of minority class instances.

**Solution 35**:
Lowering threshold from 0.50 to 0.20 classifies more instances as positive, increasing Recall (sensitivity) while decreasing Precision (more false alarms).

**Solution 36**:
$$\text{Brier Score} = \frac{1}{n} \sum_{i=1}^n (y_i - \hat{p}_i)^2$$
It evaluates probability calibration (mean squared error of predicted probabilities).

**Solution 37**:
Heteroscedasticity: error variance increases as the magnitude of predictions increases. Often addressed by predicting $\ln(y)$.

**Solution 38**:
Continuous features with many unique values provide vastly more candidate split thresholds, artificially inflating their impurity reduction over low-cardinality features.

**Solution 39**:
Permutation importance evaluates the true drop in generalization metric on unseen holdout test data when a feature is shuffled.

**Solution 40**:
The two collinear features share nearly identical predictive information; tree split algorithms split between them arbitrarily, halving both of their importance scores.

---

### Solutions: Group E (Advanced Problem Solving)

**Solution 41**:
Level-wise grows balanced trees depth-by-depth. Leaf-wise (LightGBM) splits the single leaf with highest gain anywhere in the tree, achieving lower loss with fewer leaves but risking asymmetric overfitting.

**Solution 42**:
Ordered boosting maintains models trained on independent permutations of the data, evaluating sample $i$'s residual strictly using models trained on samples preceding $i$ in the permutation.

**Solution 43**:
An oblivious tree uses the exact same feature and split threshold across all nodes at the same depth, acting as a symmetric index table for fast vectorised SIMD inference.

**Solution 44**:
GOSS keeps $100\%$ of instances with top gradients (large errors) and randomly samples a fraction $b$ of instances with small gradients, multiplying small-gradient weights by $\frac{1-a}{b}$ to preserve mathematical expectation.

**Solution 45**:
EFB bundles mutually exclusive sparse features (e.g. one-hot encoded categories that rarely co-occur) into single dense features, reducing histogram construction cost.

**Solution 46**:
Decision trees partition feature space into orthogonal bounding boxes and assign constant leaf weights. Outside the training bounding box $[x_{\min}, x_{\max}]$, predictions plateau at the outermost leaf's constant value.

**Solution 47**:
When the dataset is small and hyperparameter tuning must be performed without reporting an optimistically biased validation score.

**Solution 48**:
During split finding, candidate splits that produce leaf weights violating the monotonic constraint ($\gamma_{\text{right}} < \gamma_{\text{left}}$ for positive monotonicity) are rejected.

**Solution 49**:
1. Limit `max_depth` to 3 or 4 and use early stopping to prune trees.
2. Export model to optimized C++ runtime (ONNX, Treelite).
3. Use symmetric oblivious trees (CatBoost) for SIMD lookup execution.

**Solution 50**:
**CatBoost**. It natively processes high-cardinality categorical features using online target statistics without combinatorial one-hot explosion, and its symmetric oblivious trees provide predictable sub-millisecond inference latency.
"""))

    return cells
