"""
part12_interview_questions_40.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 23: 40 Comprehensive Technical Interview Questions and Detailed Senior-Level Answers
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 23: Forty Technical Interview Questions and Answers
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 23: Forty Technical Interview Questions and Answers

This section compiles 40 senior-level data science and machine learning engineering interview questions spanning conceptual, mathematical, algorithmic, debugging, and operational aspects of feature selection and pipeline architecture.

---

### Section 1: Conceptual & Theoretical Foundations (Q1–Q10)

#### Q1: What is the Curse of Dimensionality, and why does feature creation necessitate feature selection?
**Answer:** As the feature dimension $p$ increases, the volume of the feature space grows exponentially ($\mathcal{O}(V^p)$), causing data points to become extremely sparse. In high dimensions, all pairwise Euclidean distances converge to approximately the same value ($\lim_{p \to \infty} \frac{\text{dist}_{\max} - \text{dist}_{\min}}{\text{dist}_{\min}} \to 0$), making distance-based estimators and local density estimates fail. Furthermore, every additional uninformative feature adds random variance that models can mistakenly fit, causing overfitting. Feature selection contracts the expanded space, preserving signal while restoring sample density.

#### Q2: Contrast Filter, Wrapper, and Embedded feature selection methods across computational cost, model dependence, and ability to detect interactions.
**Answer:**
* **Filter Methods:** Fast ($\mathcal{O}(N \cdot p)$), model-agnostic, rely on intrinsic data statistics (variance, correlation, mutual information). *Limitation:* Univariate filters evaluate features in isolation and miss non-linear interactions (e.g., XOR patterns).
* **Wrapper Methods:** Slow ($\mathcal{O}(K \cdot N \cdot p^2)$), model-dependent, evaluate feature subsets using the predictive model as an objective evaluator (RFE, forward/backward selection). *Strength:* Captures feature interactions and model-specific nuances. *Limitation:* Highly prone to overfitting on small datasets.
* **Embedded Methods:** Moderate speed ($\mathcal{O}(N \cdot p \cdot \text{epochs})$), model-specific, perform selection during loss optimization ($L_1$ Lasso, tree split criteria). *Strength:* Balances computational efficiency and interaction capture without combinatorial subset searching.

#### Q3: Why does low variance not necessarily indicate that a feature has low predictive value?
**Answer:** Variance measures dispersion around the mean ($\sigma^2 = \frac{1}{N}\sum(x_i - \bar{x})^2$). In highly imbalanced classification (e.g., fraud or rare disease detection), a binary indicator flagging an extremely high-risk condition (e.g., `is_sanctioned_country`) may be active in only $0.05\%$ of samples. Its Bernoulli variance is tiny ($p(1-p) = 0.0005 \times 0.9995 \approx 0.000499$). However, when active, it may have a $100\%$ positive predictive value. Dropping features solely due to low variance can eliminate vital rare-event signals.

#### Q4: What is Freedman's Paradox, and how does it explain selection bias in machine learning pipelines?
**Answer:** Freedman (1983) demonstrated that in a regression problem with completely random noise predictors ($X \sim \mathcal{N}(0, I)$) and a random target ($y \sim \mathcal{N}(0, 1)$), performing variable screening before fitting a model produces artificially inflated $R^2$ values and statistically significant $t$-statistics purely by chance. If a practitioner selects features on the entire dataset prior to cross-validation or train/test splitting, the selection step "memorizes" random noise fluctuations that correlate with the test labels, invalidating out-of-sample error estimates.

#### Q5: Why is collinearity problematic for linear models but largely benign for gradient-boosted trees?
**Answer:** In linear models, the ordinary least squares solution is $\hat{\beta} = (X^T X)^{-1} X^T y$. When predictors are collinear, columns of $X$ are linearly dependent, causing $X^T X$ to be ill-conditioned with a near-zero determinant. This causes standard errors $\text{Var}(\hat{\beta}) = \sigma^2 (X^T X)^{-1}$ to explode, leading to wildly unstable weights and sign flips. In decision trees and gradient-boosted trees, collinearity does not cause matrix inversion failures; the tree simply chooses one of the correlated predictors at a split based on marginal impurity gain, leaving predictive accuracy intact.

#### Q6: How does tree-based Mean Decrease in Impurity (MDI) introduce bias against certain types of features?
**Answer:** MDI (Gini importance) measures the total decrease in node impurity accumulated across all splits on a given feature. Because continuous features and high-cardinality categorical variables offer vastly more candidate split thresholds than binary flags, decision trees have more statistical opportunities to find a split that reduces in-sample training impurity purely by chance. Consequently, MDI artificially inflates the importance of continuous random noise over truly informative binary features.

#### Q7: Why does Permutation Feature Importance provide a more reliable measure of generalization than MDI?
**Answer:** Permutation importance is evaluated on **unseen validation data**. It shuffles the values of a single feature across rows, destroying the feature-target relationship while maintaining marginal feature distributions, and measures the resulting drop in validation score. Because it evaluates out-of-sample performance, overfit noise features that received high in-sample MDI will produce zero or negative drops in validation score when permuted.

#### Q8: What is the primary limitation of Permutation Importance when applied to correlated features?
**Answer:** When two features $X_1$ and $X_2$ are strongly correlated, permuting $X_1$ does not severely degrade model predictions because the model can rely on $X_2$ as an alternative pathway to reconstruct the signal. As a result, both features will exhibit deceptively small permutation importance drops, misleading practitioners into concluding that neither feature is important.

#### Q9: What is the fundamental difference between Data Drift (Covariate Shift) and Concept Drift?
**Answer:**
* **Data Drift (Covariate Shift):** The marginal input distribution $P(X)$ changes over time, but the posterior target distribution $P(Y \mid X)$ remains constant. (e.g., inflation increases transaction dollar amounts, but the relative risk function for a given real purchase behavior is unchanged).
* **Concept Drift:** The conditional relationship $P(Y \mid X)$ changes over time. (e.g., fraudsters adopt new evasion techniques, causing previously safe purchasing patterns to become fraudulent).

#### Q10: Why is Average Precision (PR-AUC) preferred over ROC-AUC for severe class imbalance?
**Answer:** ROC-AUC plots True Positive Rate vs. False Positive Rate ($FPR = \frac{FP}{TN + FP}$). When negative examples vastly outnumber positive examples ($TN \gg FP$), the denominator $TN + FP$ is massive, keeping $FPR$ deceptively low even if the model produces thousands of false alarms. In contrast, Average Precision plots Precision ($\frac{TP}{TP + FP}$) against Recall ($\frac{TP}{TP + FN}$), ignoring True Negatives entirely. A drop in Precision immediately exposes high false positive rates.

---

### Section 2: Mathematical & Statistical Formulations (Q11–Q20)

#### Q11: State the mathematical formulation of the Variance Inflation Factor (VIF). What values indicate severe multicollinearity?
**Answer:** For predictor $X_j$, VIF is computed by regressing $X_j$ against all other $p - 1$ predictors:
$$X_j = \alpha_0 + \sum_{k \ne j} \alpha_k X_k + \epsilon$$
$$VIF_j = \frac{1}{1 - R_j^2}$$
where $R_j^2$ is the coefficient of determination.
* $VIF = 1.0$: Complete orthogonality.
* $VIF \ge 5.0$ ($R^2 \ge 0.80$): Moderate to high collinearity.
* $VIF \ge 10.0$ ($R^2 \ge 0.90$): Severe collinearity; standard errors are inflated by $\sqrt{10} \approx 3.16\times$.

#### Q12: State the formula for the One-Way ANOVA F-test statistic in classification.
**Answer:**
$$F = \frac{\text{MS}_{\text{between}}}{\text{MS}_{\text{within}}} = \frac{\frac{1}{K - 1} \sum_{k=1}^K n_k (\bar{x}_k - \bar{x})^2}{\frac{1}{N - K} \sum_{k=1}^K \sum_{i=1}^{n_k} (x_{ki} - \bar{x}_k)^2}$$
where $K$ is the number of target classes, $N$ is total sample size, $n_k$ is the count in class $k$, $\bar{x}_k$ is the class mean, and $\bar{x}$ is the grand mean. Under $H_0$ (equal class means), $F \sim F_{K-1, N-K}$.

#### Q13: State the mathematical definition of Mutual Information $I(X; Y)$ for continuous variables.
**Answer:**
$$I(X; Y) = \int_{\mathcal{X}} \int_{\mathcal{Y}} p(x, y) \log \left(\frac{p(x, y)}{p(x) p(y)}\right) dx \, dy = H(X) + H(Y) - H(X, Y) = H(Y) - H(Y \mid X)$$
In Scikit-learn, continuous mutual information is estimated non-parametrically using Kraskov-Stögbauer-Grassberger (KSG) $k$-nearest neighbors entropy estimators.

#### Q14: Why does Pearson's Chi-Square test require non-negative inputs? What is its formula?
**Answer:**
$$\chi^2 = \sum_{i=1}^R \sum_{j=1}^C \frac{(O_{ij} - E_{ij})^2}{E_{ij}}$$
where $O_{ij}$ is observed frequency and $E_{ij} = \frac{R_i C_j}{N}$ is expected frequency under independence. Because $E_{ij}$ represents expected counts/probabilities, negative values violate probability axioms ($P \ge 0$) and produce undefined or negative expected values, causing division by zero or nonsensical negative $\chi^2$ values.

#### Q15: Geometrically explain why $L_1$ Lasso regularization produces exact zero weights while $L_2$ Ridge does not.
**Answer:** The regularized optimization solves $\min_{\mathbf{w}} \mathcal{L}(\mathbf{w})$ subject to $\|\mathbf{w}\|_p \le t$.
* For $L_1$ ($p=1$), the constraint region is a cross-polytope (a diamond in 2D) with sharp corners lying directly on the coordinate axes ($w_j = 0$ for other coordinates). The elliptical contours of the smooth loss function $\mathcal{L}(\mathbf{w})$ typically intersect the constraint region at these non-differentiable corners, forcing coefficients to be exactly zero.
* For $L_2$ ($p=2$), the constraint region is a smooth hypersphere (a circle in 2D). Loss contours intersect tangentially at arbitrary points along the smooth boundary, shrinking weights toward zero without setting them to exact zero.

#### Q16: State the mathematical formulation of the Elastic Net penalty. What role does $\alpha$ play?
**Answer:**
$$\mathcal{R}(\mathbf{w}) = \lambda \left[ \alpha \|\mathbf{w}\|_1 + \frac{1 - \alpha}{2} \|\mathbf{w}\|_2^2 \right] = \lambda \sum_{j=1}^p \left( \alpha |w_j| + \frac{1 - \alpha}{2} w_j^2 \right)$$
where $\alpha \in [0, 1]$ is the mixing parameter (`l1_ratio` in scikit-learn).
* $\alpha = 1.0$: Pure Lasso ($L_1$).
* $\alpha = 0.0$: Pure Ridge ($L_2$).
* $0 < \alpha < 1$: Elastic Net; the strictly convex $L_2$ term enforces the grouping effect among correlated predictors, while the $L_1$ term generates sparsity.

#### Q17: Define the Population Stability Index (PSI). What do values of $0.05, 0.18,$ and $0.32$ indicate?
**Answer:**
$$PSI = \sum_{b=1}^B (A_b - E_b) \times \ln\left(\frac{A_b + \epsilon}{E_b + \epsilon}\right)$$
where $E_b$ is expected baseline proportion in bin $b$, $A_b$ is actual observation proportion in bin $b$, and $\epsilon$ is smoothing epsilon.
* $PSI = 0.05$: Stable (negligible distribution change, safe).
* $PSI = 0.18$: Moderate drift (requires active monitoring, potential degradation).
* $PSI = 0.32$: Significant drift (critical distribution shift; requires model retraining).

#### Q18: What is Brier Score, and how does it decompose mathematically?
**Answer:** Brier Score measures the mean squared error of probabilistic predictions:
$$\text{BS} = \frac{1}{N} \sum_{i=1}^N (p_i - y_i)^2$$
Murphy (1973) decomposed the Brier score into three components:
$$\text{BS} = \text{Reliability} - \text{Resolution} + \text{Uncertainty}$$
* **Reliability:** Calibration error (difference between predicted probability and empirical class frequency).
* **Resolution:** How much predicted probabilities differ from the base rate prevalence.
* **Uncertainty:** Inherent variance of the target $p_0 (1 - p_0)$.

#### Q19: Formulate the financial cost objective function for choosing an optimal decision threshold.
**Answer:**
$$\mathcal{L}(\tau) = FP(\tau) \times C_{FP} + FN(\tau) \times C_{FN}$$
$$\tau^* = \arg\min_{\tau \in [0, 1]} \mathcal{L}(\tau)$$
where $FP(\tau) = \sum_{i: y_i=0} \mathbb{I}(p_i \ge \tau)$, $FN(\tau) = \sum_{i: y_i=1} \mathbb{I}(p_i < \tau)$, $C_{FP}$ is the cost of false alarm review, and $C_{FN}$ is the financial loss of missed positive events.

#### Q20: Explain the mathematical relationship between ROC-AUC and the Wilcoxon-Mann-Whitney U-statistic.
**Answer:** The ROC-AUC is mathematically identical to the normalized Mann-Whitney $U$-statistic:
$$\text{AUC} = P(p(X^+) > p(X^-)) = \frac{U}{n_+ n_-} = \frac{1}{n_+ n_-} \sum_{i=1}^{n_+} \sum_{j=1}^{n_-} \mathbb{I}(p_i^+ > p_j^-)$$
It represents the empirical probability that a randomly chosen positive instance receives a higher predicted risk score than a randomly chosen negative instance.

---

### Section 3: Algorithm Mechanics & Pipeline Code (Q21–Q28)

#### Q21: How does `SelectFromModel` determine which features to retain?
**Answer:** `SelectFromModel` fits an estimator with feature importances (e.g., trees with `.feature_importances_`) or weights (e.g., linear models with `.coef_`). It computes an importance threshold (e.g., `threshold='mean'` or `threshold='1.25*median'`). Any feature whose importance value is greater than or equal to the threshold is retained; all others are masked out.

#### Q22: What is the computational complexity of RFECV with $p$ features, $N$ rows, and $K$-fold cross-validation when step size is 1?
**Answer:** In each fold, the model is trained $p$ times as features are eliminated one-by-one. Across $K$ folds, the total number of model fits is $K \times p$. If each model fit takes $\mathcal{O}(N \cdot m)$ for $m$ features, the cumulative training complexity is $\mathcal{O}\left(K \cdot N \cdot p^2\right)$. For large $p$ (e.g., 200 features), increasing `step=5` or `step=0.1` reduces the number of fits by $5\times$ to $10\times$.

#### Q23: Why does `OneHotEncoder(handle_unknown='ignore')` not prevent data leakage if applied outside a pipeline?
**Answer:** `handle_unknown='ignore'` prevents runtime exceptions during inference by mapping unseen categorical levels to an all-zero one-hot row. However, if `fit` is called on the entire dataset (combining train and test), the encoder registers all category levels present in the test set during training. While technically a mild categorical schema leak, the real risk is if target encoding or frequency statistics are derived across both partitions.

#### Q24: How do you extract transformed feature names from a Scikit-Learn `Pipeline` containing `ColumnTransformer` and `SelectPercentile`?
**Answer:**
```python
prep = pipeline.named_steps['prep']
selector = pipeline.named_steps['selector']
raw_encoded_names = prep.get_feature_names_out()
selected_mask = selector.get_support()
final_feature_names = raw_encoded_names[selected_mask]
```

#### Q25: Why is standard scaling necessary before $L_1$ Lasso regularized feature selection?
**Answer:** The $L_1$ penalty term is $\lambda \sum_{j=1}^p |w_j|$. If feature $X_1$ has variance $\sigma_1^2 = 10^6$ (e.g., income in dollars) and $X_2$ has variance $\sigma_2^2 = 1$ (e.g., standardized age), the model requires a weight $w_1$ that is $10^{-3}$ times smaller than $w_2$ to produce the same marginal logit change. The penalty penalizes $w_2$ $1000\times$ more heavily simply due to measurement units, prematurely zeroing out $w_2$ regardless of true predictive importance.

#### Q26: How does Sequential Forward Selection (SFS) differ from Recursive Feature Elimination (RFE)?
**Answer:**
* **SFS:** Bottom-up greedy addition. Starts with 0 features. Evaluates $p$ separate 1-feature models, adds the best. Then evaluates $p-1$ pairs, adds the best. Does *not* require the estimator to have `.coef_` or `.feature_importances_`.
* **RFE:** Top-down backward elimination. Starts with all $p$ features. Trains one model, ranks all features simultaneously via model weights, drops the weakest. Requires the estimator to expose weights.

#### Q27: How do you prevent division by zero in automated ratio feature generation?
**Answer:** Add a small positive regularization constant $\epsilon > 0$ to the denominator:
$$\text{Ratio} = \frac{\text{Numerator}}{\text{Denominator} + \epsilon}$$
Choose $\epsilon$ smaller than the smallest meaningful non-zero denominator value (e.g., $\epsilon = 10^{-4}$ or $10^{-5}$) to prevent distortion of true values while guaranteeing finite outputs.

#### Q28: How does `ColumnTransformer` handle DataFrame indices and column names?
**Answer:** By default, `ColumnTransformer` returns a NumPy `ndarray` (or SciPy `csr_matrix`), discarding original Pandas indices and column names. To preserve DataFrame structures or feature names, use `transformer.get_feature_names_out()` or configure `sklearn.set_config(transform_output="pandas")`.

---

### Section 4: Data Leakage & Debugging Scenarios (Q29–Q35)

#### Q29: What is "Point-in-Time Correctness" in entity feature engineering?
**Answer:** For any observation with timestamp $t_0$, every engineered predictor must be computed using strictly data that was recorded and available in production databases at or before $t_0$. Using a customer's total 30-day transaction volume where the 30-day window extends *past* $t_0$ introduces lookahead bias.

#### Q30: An ML engineer trains a model with 0.99 AUC. In production, AUC collapses to 0.52. What are the three most probable causes?
**Answer:**
1. **Target Proxy Leakage:** A database flag populated downstream after manual fraud review was included in training features.
2. **Lookahead Temporal Leakage:** Aggregates computed using future transactions that are unavailable at real-time authorization.
3. **Severe Temporal Covariate Shift:** Fraud syndicates changed tactics, or training data was randomly split across an active holiday season.

#### Q31: Why is target encoding especially prone to catastrophic leakage in cross-validation?
**Answer:** Naive target encoding replaces a category level with the mean of the target variable for that level: $\bar{y}_c = \frac{1}{N_c} \sum_{i \in c} y_i$. If computed across all rows, row $i$'s own target value $y_i$ is directly included in its own input feature representation. For rare categories ($N_c = 1$), the feature becomes an exact copy of the target! Out-of-fold target encoding with additive smoothing is required.

#### Q32: A data science pipeline achieves 0.91 AUC during random 5-fold CV, but only 0.72 AUC on a chronological holdout test set. Why?
**Answer:** Random cross-validation leaks customer behavioral states and macro-temporal trends. If Customer A has 10 transactions over 6 months, random splitting places 8 in train and 2 in test. The model effectively memorizes Customer A's identity and specific baseline patterns. In production (chronological test), the model must predict future transactions for both existing and completely new customers.

#### Q33: How does correlation pruning with an arbitrary retention rule harm a machine learning pipeline?
**Answer:** If features $X_1$ and $X_2$ have $r = 0.88$, arbitrarily dropping $X_1$ based on column alphabetical order or DataFrame position can drop the feature that has a $0.45$ target correlation while keeping one that has a $0.15$ target correlation. Correlation pruning must use an explicit retention policy (e.g., retain feature with higher target correlation or fewer missing values).

#### Q34: What happens if an unhandled categorical level appears in production inference?
**Answer:** If the one-hot encoder was trained with default settings (`handle_unknown='error'`), the inference script will throw a fatal `ValueError: Found unknown categories ['new_category'] in column 0 during transform`. This crashes production API endpoints.

#### Q35: Why must decision threshold optimization be performed strictly on the validation set?
**Answer:** The decision threshold $\tau$ is a hyperparameter. Searching over $\tau \in [0, 1]$ on the test set fits the operating cutoff to the random error distribution of the test sample. The test set must be used only to obtain an unbiased final estimate of performance using the fixed threshold chosen on the validation set.

---

### Section 5: Production Architecture & Real-World Operations (Q36–Q40)

#### Q36: Why can a saved Scikit-Learn `Pipeline` artifact NOT fix invalid upstream historical aggregations?
**Answer:** A Scikit-Learn pipeline executes functional transformations on the tabular data passed into its input buffer. If the upstream data extraction pipeline (SQL, dbt, Feature Store) computed `historical_avg_amount` using future data, the matrix fed into the pipeline is already contaminated. A pipeline guarantees transformation hygiene *from the feature matrix forward*, but cannot enforce point-in-time correctness of raw table extraction.

#### Q37: How do you monitor feature drift in production when ground truth fraud labels take 60–90 days to settle (chargeback lag)?
**Answer:** Because true labels $y$ are delayed by 2–3 months due to bank chargeback settlement cycles, supervised metrics (AUC, Precision) cannot be evaluated in real time. Instead, monitor **unsupervised data drift metrics**:
1. Compute Population Stability Index (PSI) daily on input features against the training baseline.
2. Monitor missingness rates per feature.
3. Track predicted probability distribution drift (KS-test on model output scores).

#### Q38: What security vulnerability is associated with serializing pipelines using Python's `pickle` or `joblib`?
**Answer:** `pickle` and `joblib` serialize arbitrary Python bytecode. Deserializing an untrusted model file allows malicious actors to execute arbitrary operating system commands via `__reduce__` exploit payloads. In production, model artifacts should be stored in cryptographically signed, access-controlled artifact registries (e.g., MLflow, AWS S3 with IAM KMS encryption).

#### Q39: How do you balance model inference latency against feature engineering richness in real-time scoring systems?
**Answer:** In sub-50ms transaction APIs:
1. Pre-compute heavy historical entity aggregates asynchronously in an offline batch feature store and cache them in an in-memory key-value store (e.g., Redis).
2. Compute lightweight point-in-time features (ratios, cyclical math) synchronously in-process.
3. Use feature selection to strictly prune low-impact features, minimizing the number of keys queried and array transformations required during inference.

#### Q40: In credit scoring or regulated banking, why are complex automated interactions often rejected by model governance committees?
**Answer:** Regulatory frameworks (e.g., US Fair Credit Reporting Act, Equal Credit Opportunity Act, EU AI Act) mandate that lenders provide **Adverse Action Notices** detailing the specific financial factors that caused an application rejection. Complex multiplicative interactions ($X_1 \cdot X_2 / X_3$) make isolating individual variable impacts legally ambiguous and difficult to explain to consumers and regulatory examiners.
"""))

    return cells
