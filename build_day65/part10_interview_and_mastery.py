"""part10_interview_and_mastery.py

Defines Chapters 23 & 24:
- Chapter 23: Technical Interview Preparation (40 Questions across 5 categories)
- Chapter 24: Quick-Reference Cheat Sheets, Mastery Test (20 questions with answer key), and Day 66 Preview
"""

def get_cells():
    cells = []

    # Markdown Intro to Chapter 23
    cells.append(("markdown", """# Chapter 23: Technical Interview Preparation (40 Questions)

This chapter provides **40 rigorous technical interview questions** across 5 core domains:
1. Feature Engineering Concepts & Strategies (Q1–Q8)
2. Multicollinearity Detection & Remediation (Q9–Q16)
3. Filter, Wrapper, and Embedded Selection (Q17–Q24)
4. Leakage Prevention and Cross-Validation (Q25–Q32)
5. Production Considerations and System Design (Q33–Q40)

Every entry includes: **Short Answer**, **Deep Dive**, **Code / Formulation**, and **Common Interview Trap / Follow-up**.
"""))

    # Questions 1 to 8: Category 1
    cells.append(("markdown", """### Category 1: Feature Engineering Concepts & Strategies (Q1–Q8)

#### Q1: What is the fundamental difference between feature selection, feature extraction, and feature transformation?
- **Short Answer**: Feature selection chooses an optimal subset of original features without altering their representation. Feature extraction projects the original feature space into a new, lower-dimensional space (e.g., PCA, autoencoders). Feature transformation alters the mathematical scale or distribution of individual features (e.g., log, Box-Cox, standard scaling) while preserving original dimensionality and identity.
- **Deep Dive**: In selection, the mapping is $f: \\mathbb{R}^p \\to \\mathbb{R}^k$ where $k < p$ by column indexing $X[:, S]$. In extraction, $Z = X W$ where $W \\in \\mathbb{R}^{p \\times k}$ creates linear or non-linear combinations, losing direct physical interpretability. In transformation, $g(x_j)$ maps each feature independently.
- **Code**:
```python
# Selection: df[['sqft', 'bedrooms']]
# Extraction: PCA(n_components=2).fit_transform(df)
# Transformation: np.log1p(df['income'])
```
- **Interview Trap**: Candidates often claim PCA is a feature selection method. Clarify that PCA is feature *extraction* because the principal components are linear combinations of all original inputs.

---

#### Q2: Why can feature engineering outperform complex non-linear models on tabular data?
- **Short Answer**: Feature engineering injects explicit domain physics, accounting identities, and invariant symmetries directly into the representation. When a linear model receives the correct multiplicative ratios or boundary flags, it achieves optimal inductive bias with minimal variance.
- **Deep Dive**: The universal approximation theorem guarantees non-linear models *can* approximate functions given infinite data, but finite-sample risk $R(\\hat{f}) \\le R(f^*) + \\mathcal{O}(\\sqrt{V/N})$ depends on VC-dimension $V$. Engineering the true interaction $x_1/x_2$ directly reduces hypothesis space complexity.
- **Trap**: Assuming deep learning makes feature engineering obsolete on tabular datasets. Empirically, tree-based models and regularized linear models with engineered features consistently match or outperform un-engineered tabular deep nets.

---

#### Q3: When should you use cyclical sine/cosine encoding versus one-hot encoding for temporal features?
- **Short Answer**: Use cyclical encoding for continuous periodic cycles (hour of day, day of year) in linear, neural, and distance-based models to preserve geometric wrap-around. Use one-hot or tree splits if the relationship has sharp step-function discontinuities.
- **Deep Dive**: Linear distance between Dec 31 ($t=365$) and Jan 1 ($t=1$) is $\\Delta = 364$ in ordinal encoding. Projecting onto the 2D unit circle $x = \\sin(2\\pi t/T), y = \\cos(2\\pi t/T)$ ensures Euclidean distance $\|(\\sin t_1 - \\sin t_2, \\cos t_1 - \\cos t_2)\|_2 = 2|\\sin(\\pi(t_1 - t_2)/T)|$, which is continuous and invariant across the boundary.
- **Trap**: Cyclical encoding creates a circular manifold in 2D. Decision trees struggle to isolate quadrants with axis-aligned splits; for trees, simple raw integer or month indicators are often superior.

---

#### Q4: What is the "dummy variable trap", and how does regularized regression handle it differently from OLS?
- **Short Answer**: The dummy variable trap occurs when all $K$ categories of a nominal feature are one-hot encoded with an intercept present, causing exact multicollinearity ($\sum d_k = 1$). OLS fails due to a singular matrix, whereas Ridge and Lasso handle all $K$ dummies gracefully through regularization.
- **Deep Dive**: In OLS, $\\det(X^T X) = 0$, so $(X^T X)^{-1}$ does not exist. Ridge solves $(X^T X + \\alpha I)^{-1} X^T y$. Because $\\alpha > 0$, the eigenvalues $\\lambda_i + \\alpha > 0$ guarantee strict positive definiteness.
- **Trap**: Dropping a dummy level in Lasso introduces asymmetry because the dropped reference category coefficient is forced to zero and cannot be penalized.

---

#### Q5: How do you handle target encoding for high-cardinality categorical features without inducing target leakage?
- **Short Answer**: Use out-of-fold (OOF) computation combined with empirical Bayes smoothing toward the global target prior, and optionally inject Gaussian noise during training.
- **Deep Dive**: The m-estimate smoothed value is $\\hat{x}_c = \\frac{n_c \\bar{y}_c + m \\bar{y}_{global}}{n_c + m}$. Out-of-fold partitioning guarantees that observation $i$'s own target $y_i$ is excluded from the calculation of $\\bar{y}_c$.
- **Trap**: Computing category means across the entire dataset prior to $K$-fold cross-validation is a critical leakage flaw.

---

#### Q6: Why is standardizing or scaling mandatory before creating polynomial and interaction features in regularized models?
- **Short Answer**: If features have disparate scales, squaring or multiplying them produces variance disparities proportional to the square of their units ($x^2 \\propto \\text{unit}^2$), causing regularizers to disproportionately penalize or ignore terms.
- **Deep Dive**: $L_2$ penalty adds $\\alpha \\sum \\beta_j^2$. If $x_1 \\in [0, 1]$ and $x_2 \\in [0, 10^5]$, their interaction term $x_1 x_2 \\in [0, 10^5]$ will require an infinitesimally small coefficient $\\beta$, shielding it from penalty, whereas a normalized feature gets heavily shrunk.
- **Trap**: Scaling *after* computing polynomial terms versus *before*. Typically, compute polynomials on standardized features or scale the combined matrix before applying $L_1/L_2$ regularization.

---

#### Q7: What are the mathematical and computational risks of using raw Unix timestamps in linear models?
- **Short Answer**: Raw Unix timestamps (seconds or nanoseconds since 1970) are on the order of $10^9$ to $10^{18}$. Multiplying by these values causes floating-point roundoff errors, catastrophic cancellation in matrix inversion, and gradient explosion.
- **Deep Dive**: Condition number $\\kappa(X)$ explodes when column norms differ by $10^{10}$. SVD loses precision when singular values differ by more than the machine epsilon ($2^{-52} \\approx 2.2 \\times 10^{-16}$).
- **Trap**: Forgetting to convert timestamps to days/years relative to a fixed study baseline date before model ingestion.

---

#### Q8: How do you mathematically prevent division-by-zero errors when creating ratio features?
- **Short Answer**: Clamp the denominator using a strictly positive floor parameter: $\\tilde{x}_{den} = \\text{sign}(x_{den}) \\cdot \\max(|x_{den}|, \\epsilon)$, or use domain-informed pseudo-counts (Laplace smoothing).
- **Deep Dive**: Pure zeros yield IEEE 754 `inf` or `nan`. Clamping prevents unbounded asymptotes as $x_{den} \\to 0$:
```python
ratio = num / np.where(np.abs(den) < eps, np.sign(den) * eps + eps, den)
```
- **Trap**: Using `np.clip(den, 0, None)` still allows zero if the minimum is set to 0. The minimum must be strictly positive (e.g., $10^{-6}$ or $1.0$).
"""))

    # Questions 9 to 16: Category 2
    cells.append(("markdown", """### Category 2: Multicollinearity Detection & Remediation (Q9–Q16)

#### Q9: What is multicollinearity, and what is its exact mathematical impact on OLS estimators?
- **Short Answer**: Multicollinearity is near-linear dependence among predictor columns. It leaves predictions $\\hat{y}$ largely unaffected but causes the variance of coefficient estimates $\\text{Var}(\\hat{\\beta})$ to explode, rendering individual coefficients uninterpretable.
- **Deep Dive**: OLS covariance is $\\text{Cov}(\\hat{\\beta}) = \\sigma^2 (X^T X)^{-1}$. When columns are collinear, eigenvalues $\\lambda_{\\min}(X^T X) \\to 0$, causing $(X^T X)^{-1}$ diagonal entries to approach infinity: $\\text{Var}(\\hat{\\beta}_j) = \\frac{\\sigma^2}{(1 - R_j^2) \\sum (x_{ij} - \\bar{x}_j)^2}$.
- **Trap**: Claiming multicollinearity reduces model predictive power ($R^2$). High collinearity degrades coefficient interpretability, not overall in-sample prediction accuracy.

---

#### Q10: How is Variance Inflation Factor (VIF) defined mathematically, and why does VIF $\ge 10$ signal a problem?
- **Short Answer**: $\\text{VIF}_j = \\frac{1}{1 - R_j^2}$, where $R_j^2$ is the coefficient of determination from regressing $x_j$ onto all other predictors $X_{-j}$. A VIF of 10 means the variance of $\\hat{\\beta}_j$ is 10 times larger than if $x_j$ were orthogonal to other predictors.
- **Deep Dive**: A VIF of 10 corresponds to $1 - R_j^2 = 0.10 \\implies R_j^2 = 0.90$. This indicates that 90% of feature $j$'s variance is linearly explainable by existing features.
- **Trap**: Believing VIF must always be below 5 or 10. In polynomial models ($x, x^2$), high VIF is structural and harmless to prediction.

---

#### Q11: What is the Condition Number of a design matrix, and how does it relate to matrix inversion error?
- **Short Answer**: The condition number $\\kappa(X) = \\frac{\\sigma_{\\max}}{\\sigma_{\\min}}$ is the ratio of the largest to smallest singular value of the standardized design matrix. It bounds the relative error amplification in the solution $\\hat{\\beta}$ under perturbations in data $y$.
- **Deep Dive**: Perturbation bound: $\\frac{\\|\\delta \\hat{\\beta}\\|}{\\|\\hat{\\beta}\\|} \\le \\kappa(X) \\frac{\\|\\delta y\\|}{\\|y\\|}$. If $\\kappa(X) = 10^k$, numerical solvers can lose up to $k$ digits of arithmetic precision.
- **Trap**: Computing $\\kappa$ on unstandardized data. Scale differences artificially inflate $\\kappa$ without true collinearity.

---

#### Q12: Why does low pairwise correlation NOT guarantee the absence of multicollinearity?
- **Short Answer**: Pairwise correlation only measures linear dependence between two features at a time. A feature can be a perfect linear combination of three or more other features while having modest pairwise correlations with each individual feature.
- **Deep Dive**: Let $x_3 = x_1 + x_2$, where $x_1, x_2 \\sim \\text{i.i.d. } \\mathcal{N}(0, 1)$. Then $\\text{Corr}(x_1, x_3) = 1/\\sqrt{2} \\approx 0.707$, which is below typical pairwise cutoff thresholds ($0.85$), yet $R_3^2 = 1.0$ and $\\text{VIF}_3 = \\infty$.
- **Trap**: Relying exclusively on correlation heatmaps to diagnose multicollinearity. Always inspect VIF or condition numbers.

---

#### Q13: How does Ridge regression numerically resolve multicollinearity?
- **Short Answer**: Ridge adds an $L_2$ penalty $\\alpha I$ to $X^T X$, shifting all eigenvalues upward by $\\alpha$ and strictly bounding the condition number.
- **Deep Dive**: The eigenvalues of $(X^T X + \\alpha I)$ are $\\lambda_i + \\alpha$. The condition number drops from $\\frac{\\lambda_1}{\\lambda_p}$ to $\\frac{\\lambda_1 + \\alpha}{\\lambda_p + \\alpha} < \\frac{\\lambda_1}{\\lambda_p}$, preventing singular inversion.
- **Trap**: Thinking Ridge eliminates redundant features. Ridge retains all features, shrinking correlated weights smoothly together.

---

#### Q14: How does Lasso handle two perfectly collinear features compared to Ridge?
- **Short Answer**: Ridge shrinks their coefficients equally ($\\beta_1 = \\beta_2$), sharing the weight. Lasso arbitrarily picks one feature and drives the other strictly to zero, depending on infinitesimal noise.
- **Deep Dive**: Lasso's $L_1$ ball has sharp corners. On a collinear hyperplane, the contour of the loss function touches the diamond face along an entire edge, creating non-unique or arbitrary single-coordinate selections.
- **Trap**: Assuming Lasso chooses the "better" or "causal" feature among collinear predictors. The choice is often stochastic.

---

#### Q15: What is Elastic Net, and why is it preferred over Lasso when strong multicollinearity exists?
- **Short Answer**: Elastic Net combines $L_1$ and $L_2$ penalties: $\\mathcal{L} = \\|y - X\\beta\\|^2 + \\alpha \\rho \\|\\beta\\|_1 + \\frac{\\alpha(1-\\rho)}{2} \\|\\beta\\|_2^2$. The $L_2$ term enforces a "grouping effect" where collinear predictors are selected together, while $L_1$ enforces sparsity.
- **Deep Dive**: Zou & Hastie (2005) proved that for Elastic Net, $|\\hat{\\beta}_i - \\hat{\\beta}_j| \\le \\frac{\\sqrt{2(1-r)}}{\\alpha(1-\\rho)} \\|y\\|$, ensuring correlated features ($r \\to 1$) receive nearly equal weights.
- **Trap**: Treating $\\rho$ (the $L_1$ ratio) as fixed. It must be tuned via cross-validation.

---

#### Q16: When should you deliberately KEEP multicollinear features in a machine learning system?
- **Short Answer**: When maximum predictive accuracy is the sole objective and regularized or tree-based models are used, or when testing specific structural control hypotheses in econometric settings.
- **Deep Dive**: Prediction variance $\\text{Var}(\\hat{y}_0) = x_0^T (X^T X)^{-1} x_0 \\sigma^2$ is small when new queries $x_0$ follow the same collinear covariance structure as the training distribution.
- **Trap**: Automatically stripping collinear features in Kaggle competitions or pure predictive pipelines where Ridge/LightGBM extracts signal from subtle residual differences.
"""))

    # Questions 17 to 24: Category 3
    cells.append(("markdown", """### Category 3: Filter, Wrapper, and Embedded Selection (Q17–Q24)

#### Q17: Compare Filter, Wrapper, and Embedded feature selection across computational complexity, interaction capture, and risk of overfitting.
- **Short Answer**:
  - **Filter**: Fastest ($\mathcal{O}(p)$), misses feature interactions, lowest risk of overfitting.
  - **Wrapper**: Slowest ($\mathcal{O}(2^p)$ or $\mathcal{O}(k \cdot p)$), captures interactions, highest risk of overfitting to validation folds.
  - **Embedded**: Balanced ($\mathcal{O}(p \\cdot \\text{fit})$), captures model-specific interactions, intermediate overfitting risk controlled by regularization.
- **Deep Dive**: Filter ranks $x_j$ independently of model dynamics. Wrapper uses the downstream learning algorithm as an evaluation black box. Embedded penalizes complexity directly inside the objective function ($\min \\mathcal{L}(\\beta) + \\Omega(\\beta)$).
- **Trap**: Assuming filter methods are always inferior. On datasets with $p > 100,000$ (genomics), filters are often the only computationally tractable initial pruning step.

---

#### Q18: What is Mutual Information, and why does it detect non-linear dependencies that Pearson correlation misses?
- **Short Answer**: Mutual Information $I(X; Y) = \\iint p(x, y) \\log \\frac{p(x, y)}{p(x)p(y)} dx dy$ measures the Kullback-Leibler divergence between joint and marginal distributions. It is non-negative and equals zero if and only if $X$ and $Y$ are strictly statistically independent.
- **Deep Dive**: Pearson correlation $r = \\frac{\\text{Cov}(X, Y)}{\\sigma_X \\sigma_Y}$ measures linear alignment. If $Y = X^2$ with $X \\sim \\mathcal{U}(-1, 1)$, $\\text{Cov}(X, Y) = 0$, so $r = 0$. In contrast, $I(X; Y) = H(Y) - H(Y|X) > 0$.
- **Trap**: Estimating mutual information on small continuous datasets using $k$-NN can produce substantial variance and upward bias.

---

#### Q19: How does Recursive Feature Elimination (RFE) work algorithmically?
- **Short Answer**: RFE fits an estimator on all features, ranks features by model weights ($|\\beta_j|$ or feature importance), prunes the least important feature(s), and repeats iteratively until the desired feature count is reached.
- **Deep Dive**: Greedy backward elimination:
  1. Train model on active set $S_t$.
  2. Compute ranking criterion $c_j = (\\beta_j)^2$ or tree importance.
  3. Remove feature with smallest $c_j$: $S_{t+1} = S_t \\setminus \\{j^*\\}$.
  4. Repeat until $|S| = k$.
- **Trap**: Using unregularized OLS as the base estimator in RFE when collinearity is present.

---

#### Q20: What is the difference between Sequential Forward Selection (SFS) and Sequential Backward Selection (SBS)?
- **Short Answer**: SFS starts with an empty set and greedily adds the feature that maximizes cross-validated score. SBS starts with all features and greedily removes the least useful feature.
- **Deep Dive**: SFS cannot detect feature synergies if neither feature is informative in isolation (e.g., parity/XOR problems). SBS evaluates features in the context of all others, preserving complementary pairs, but is computationally expensive when $p$ is large.
- **Trap**: SFS is susceptible to early greedy traps; SBS is intractable if $p > N$ for estimators requiring non-singular designs.

---

#### Q21: Why does Lasso yield sparse solutions while Ridge does not?
- **Short Answer**: The $L_1$ norm has non-differentiable sharp corners on the coordinate axes. The elliptical contours of the sum of squared errors are geometrically likely to intersect the $L_1$ constraint diamond at an axis vertex where one or more coordinates equal zero.
- **Deep Dive**: The subgradient optimality condition for Lasso is:
  $\\hat{\\beta}_j = \\mathcal{S}\\left(\\frac{1}{N} X_j^T r_{-j}, \\alpha\\right) = \\text{sign}(c_j) \\max(|c_j| - \\alpha, 0)$.
  If $|c_j| \\le \\alpha$, $\\hat{\\beta}_j$ is set identically to 0. Ridge shrinks via $\\frac{c_j}{1 + \\alpha}$, which is strictly non-zero for any finite $\\alpha$.
- **Trap**: Thinking Lasso sets features to zero if they have zero correlation with $y$. It sets them to zero if their marginal contribution given other features is less than $\\alpha$.

---

#### Q22: What is the Boruta algorithm, and how does it utilize shadow features?
- **Short Answer**: Boruta creates randomized copies ("shadow features") of all original features, trains a Random Forest, and tests whether each original feature achieves significantly higher importance than the maximum shadow feature importance across iterations.
- **Deep Dive**: Under the null hypothesis, an irrelevant feature performs no better than its permuted shadow copy. A binomial two-sided statistical test decides whether to confirm or reject features over multiple iterations.
- **Trap**: Boruta selects *all relevant* features rather than a minimal optimal subset. It deliberately retains redundant informative features.

---

#### Q23: What is Minimum Redundancy Maximum Relevance (MRMR)?
- **Short Answer**: MRMR selects features sequentially by balancing individual relevance with the target against average redundancy with already selected features: $\\max_{x_j} [I(x_j; y) - \\frac{1}{|S|} \\sum_{x_s \\in S} I(x_j; x_s)]$.
- **Deep Dive**: The mutual information difference formulation penalizes collinear candidates that duplicate information already present in the chosen set $S$.
- **Trap**: Computing continuous pairwise mutual information across thousands of candidates can become computationally prohibitive without discretization.

---

#### Q24: What is the difference between model-based feature importance and permutation feature importance?
- **Short Answer**: Model-based importance (e.g., Gini impurity or coefficient magnitudes) reflects training-set loss decreases. Permutation feature importance shuffles a feature column on a validation set and measures the drop in out-of-sample performance metric.
- **Deep Dive**: Gini importance is biased toward high-cardinality features and reflects training fit. Permutation importance:
  $\\text{PFI}_j = L(X^{\\text{perm}(j)}, y) - L(X, y)$ on holdout data.
- **Trap**: When two features are collinear, permuting one has minimal impact because the model uses the duplicate, causing permutation importance to artificially underestimate both features.
"""))

    # Questions 25 to 32: Category 4
    cells.append(("markdown", """### Category 4: Leakage Prevention & Cross-Validation (Q25–Q32)

#### Q25: Define data leakage and distinguish between target leakage and train-test contamination.
- **Short Answer**: Data leakage occurs when information from outside the training dataset is used to build the model. Target leakage occurs when predictors contain information about the target that is unavailable at inference time. Train-test contamination occurs when validation or test set statistics influence training preprocessing.
- **Deep Dive**: Target leakage: $P(X | \\text{deployment}) \\ne P(X | \\text{training})$ because feature $X_j$ is a downstream effect of $Y$. Contamination: $\\hat{\\mu}_{global} = \\frac{1}{N_{tr}+N_{te}} \\sum x_i$ couples folds.
- **Trap**: Believing high cross-validation scores prove zero data leakage. If target leakage exists in raw data, CV scores will be deceptively near-perfect.

---

#### Q26: Why does feature selection inside cross-validation yield different results than feature selection before cross-validation?
- **Short Answer**: Selection before CV uses the target values of the validation folds to pick features, artificially inflating validation accuracy. Selection inside CV refits the selector on the training split only, providing an honest generalization estimate.
- **Deep Dive**: In the extreme case of pure Gaussian noise ($X \\sim \\mathcal{N}(0, I), y \\sim \\mathcal{N}(0, 1)$), screening top 10 features before CV yields validation $R^2 \\approx 0.80$. Performing selection inside CV yields true $R^2 \\le 0$.
- **Trap**: Standardizing before CV produces modest optimistic bias, but feature selection before CV produces severe, catastrophic optimistic bias.

---

#### Q27: How does Nested Cross-Validation work, and when is it necessary?
- **Short Answer**: Nested CV uses an outer loop to evaluate model generalization and an inner loop for hyperparameter tuning and feature selection. It is necessary when the dataset is small and hyperparameter optimization overfits standard CV.
- **Deep Dive**:
  - Outer loop (e.g., 5 folds): Splits data into Outer-Train and Outer-Test.
  - Inner loop (e.g., 3 folds): Optimizes parameters on Outer-Train.
  - The winner is evaluated on Outer-Test, eliminating hyperparameter selection bias.
- **Trap**: Returning a "model" from nested CV. Nested CV evaluates the *procedure*; the final deployable model must be trained on the entire dataset using the best hyperparameters found.

---

#### Q28: How should cross-validation be structured for time-series forecasting with feature engineering?
- **Short Answer**: Use rolling-origin or expanding-window temporal validation (`TimeSeriesSplit`). Feature engineering (lagging, rolling means) must strictly use data prior to the forecast origin timestamp $t$.
- **Deep Dive**: Standard $K$-fold randomly shuffles rows, predicting the past from future information ($t+1 \\to t$). Temporal CV guarantees $\\max(\\text{Train}_{time}) < \\min(\\text{Val}_{time})$.
- **Trap**: Using future rows to compute rolling averages (e.g., centered 7-day rolling window) causes severe lookahead leakage.

---

#### Q29: What is Group K-Fold, and what real-world failure mode does it prevent?
- **Short Answer**: Group K-Fold ensures that all observations from the same entity (patient, customer, property) reside entirely within either the training fold or the validation fold, never split across both.
- **Deep Dive**: If a patient has 20 medical scans, standard CV leaks patient-specific anatomical idiosyncrasies across folds. Group K-Fold tests generalization to unseen entities.
- **Trap**: Randomly splitting grouped tabular data leads to models that memorize individual cluster identities instead of learning universal underlying patterns.

---

#### Q30: What is selection stability, and why can an optimal feature selector pick different features across CV folds?
- **Short Answer**: Selection stability measures how consistently a selection algorithm picks the same feature subset across different data samples. High collinearity causes stochastic switching between equivalent predictors across folds.
- **Deep Dive**: Measured via the Jaccard index or Kuncheva index $I_K(S_1, S_2) = \\frac{r \\cdot p - k^2}{k(p-k)}$. Low stability indicates that while predictive performance is stable, individual feature attribution is volatile.
- **Trap**: Assuming an unstable feature selector is "broken." When two features have correlation $0.99$, picking either one is mathematically valid.

---

#### Q31: How do you mathematically detect if a feature is leaking the target?
- **Short Answer**: Compute bivariate mutual information, correlation, and single-feature out-of-sample $R^2$. Any feature achieving near-perfect correlation ($|r| > 0.98$) or yielding an AUC/R² close to 1.0 in isolation should be flagged for audit.
- **Deep Dive**: Look for post-event indicators where feature timestamps postdate target event timestamps ($t_{\\text{feature}} > t_{\\text{target}}$).
- **Trap**: Relying strictly on automated thresholds; domain context is required to determine whether high correlation reflects leakage or genuine predictive signal.

---

#### Q32: Why is `sklearn.pipeline.Pipeline` the industry standard for preventing leakage?
- **Short Answer**: It encapsulates transformers and estimators into a single object, ensuring `.fit()` is called exclusively on training folds, and `.transform()` applies learned training parameters to validation/test folds without re-estimating them.
- **Deep Dive**: The pipeline enforces sequential execution integrity:
  $\\hat{\\theta}_{tr} = \\text{Transformer.fit}(X_{tr}), \\quad X_{te}^{\\text{prep}} = \\text{Transformer.transform}(X_{te}; \\hat{\\theta}_{tr})$.
- **Trap**: Writing preprocessing scripts where parameters (mean, quantiles) are calculated globally in pandas before converting to scikit-learn.
"""))

    # Questions 33 to 40: Category 5
    cells.append(("markdown", """### Category 5: Production Considerations & System Design (Q33–Q40)

#### Q33: How do you design an automated feature engineering pipeline that meets a 10 ms p99 inference latency budget?
- **Short Answer**: Precompute static batch features in a feature store, eliminate heavy online lookups, replace complex text/graph transformations with lightweight vector operations, and bundle transformations into compiled C/Rust or ONNX runtimes.
- **Deep Dive**: Online latency breakdown: $T_{\\text{total}} = T_{\\text{fetch}} + T_{\\text{transform}} + T_{\\text{predict}}$. Use vectorized NumPy array slicing rather than pandas DataFrame overhead, which carries 10–50x function call latency.
- **Trap**: Relying on pandas `.apply()` inside online real-time inference endpoints.

---

#### Q34: What is training-serving skew, and how does it originate from feature engineering differences?
- **Short Answer**: Training-serving skew is a discrepancy between model performance in offline training and online serving. It occurs when online features are computed using different code, data sources, or logic than offline training features.
- **Deep Dive**: If the offline pipeline uses SQL with zero-padding and the online Go/Java service uses null defaults, $P_{\\text{train}}(X) \\ne P_{\\text{serve}}(X)$, degrading model accuracy silently.
- **Trap**: Maintaining two independent codebases (e.g., Python for training, C++ for production serving) without unified integration testing.

---

#### Q35: How does a Feature Store (e.g., Feast, Hopsworks) prevent training-serving skew and temporal leakage?
- **Short Answer**: It acts as a single centralized repository defining feature logic once. It provides point-in-time correct historical joins for training ("time-travel") and low-latency key-value lookups (Redis) for online inference.
- **Deep Dive**: Point-in-time correctness joins feature values valid at timestamp $t_{\\text{event}}$, eliminating future lookahead bias in historical training datasets.
- **Trap**: Believing a feature store is just a database. Its primary value is dual storage (offline parquet/warehouse + online key-value) with unified definitions.

---

#### Q36: How should feature drift and concept drift be monitored in production after feature selection?
- **Short Answer**: Monitor feature drift by tracking input distribution changes using Population Stability Index (PSI) or Kolmogorov-Smirnov (KS) tests. Monitor concept drift by tracking changes in prediction error $P(Y | X)$ as ground truth labels arrive.
- **Deep Dive**: $\\text{PSI} = \\sum (P_i - Q_i) \\ln(P_i / Q_i)$. A $\\text{PSI} > 0.2$ indicates substantial distributional shift requiring model retraining.
- **Trap**: Only monitoring model output predictions while ignoring input feature distribution shifts.

---

#### Q37: How do you handle missing values in production when some features were selected using complete-case analysis?
- **Short Answer**: Complete-case analysis (dropping NaNs) in training causes production crashes when live records contain missing fields. Build explicit imputation stages (`SimpleImputer`, `IterativeImputer`) inside the production Pipeline.
- **Deep Dive**: Include missingness indicators (`MissingIndicator`) so the model can learn whether missingness itself is informative (Missing Not At Random).
- **Trap**: Imputing test records with the mean of the test batch instead of the training set mean.

---

#### Q38: What are the trade-offs of using automated feature generation libraries (Featuretools, tsfresh)?
- **Short Answer**: They discover non-obvious relational aggregations automatically, but generate massive combinatorial feature spaces ($10^4+$ columns) containing collinear noise, requiring aggressive downstream feature selection and increasing memory/compute costs.
- **Deep Dive**: Automated generation scales as $\\mathcal{O}(D^L)$ where $D$ is dataset depth and $L$ is primitive recursion level. Without domain filtering, it generates meaningless features (e.g., sum of phone numbers).
- **Trap**: Passing unconstrained automated features directly into unregularized models.

---

#### Q39: When should you retire or prune features from an existing production model?
- **Short Answer**: Retire features when their maintenance or upstream compute cost exceeds their marginal accuracy benefit, when their upstream source is deprecated, when missingness exceeds thresholds, or when permutation importance drops to zero across retraining cycles.
- **Deep Dive**: Technical debt: each active feature requires upstream schema monitoring, drift detection, and pipeline compute. Pruning non-essential features reduces pipeline fragility.
- **Trap**: Keeping hundreds of low-importance features "just in case," accumulating technical debt.

---

#### Q40: How do you explain the choice between a 50-feature baseline and an 8-feature selected model to executive stakeholders?
- **Short Answer**: Frame the 8-feature model around business risk, operational reliability, regulatory compliance, and system latency. Show that the 8-feature model captures 97% of predictive power while reducing data pipeline points of failure by 84%.
- **Deep Dive**: Prepare a Pareto frontier curve showing Performance vs. Feature Count. Explain that fewer features mean lower latency, easier auditing, faster debugging, and reduced operational fragility.
- **Trap**: Focusing exclusively on technical metrics (e.g., $R^2$ dropping from 0.92 to 0.90) without translating the trade-off into cost, risk, and operational stability.
"""))

    # Chapter 24: Cheat Sheets, Mastery Exam, Summary & Preview
    cells.append(("markdown", """# Chapter 24: Cheat Sheets, Mastery Exam, Summary & Roadmap

---

## 1. Quick-Reference Cheat Sheets

### Feature Selection Methods Comparison Table
| Method | Complexity | Captures Interactions | Collinearity Handling | Primary Python Tool |
| :--- | :--- | :--- | :--- | :--- |
| **VarianceThreshold** | $\\mathcal{O}(N p)$ | No | Ignores | `VarianceThreshold(threshold=0.01)` |
| **F-Regression** | $\\mathcal{O}(N p)$ | No (Linear only) | Keeps collinear duplicates | `SelectKBest(f_regression, k=k)` |
| **Mutual Information** | $\\mathcal{O}(N p \\log N)$ | Non-linear pairwise | Keeps collinear duplicates | `SelectKBest(mutual_info_regression)` |
| **RFE (Ridge)** | $\\mathcal{O}(k \\cdot N p)$ | Yes (Model-dependent) | Resolves via $L_2$ shrinkage | `RFE(Ridge(), n_features_to_select=k)` |
| **Lasso ($L_1$)** | $\\mathcal{O}(N p \\cdot \\text{iter})$ | Yes (Linear additive) | Selects one arbitrarily | `SelectFromModel(LassoCV())` |
| **Elastic Net** | $\\mathcal{O}(N p \\cdot \\text{iter})$ | Yes (Linear additive) | Groups collinear predictors | `SelectFromModel(ElasticNetCV())` |
| **Permutation Importance** | $\\mathcal{O}(B \\cdot N p)$ | Model-agnostic | Shared dilution across collinear | `sklearn.inspection.permutation_importance` |

---

### Multicollinearity Diagnostic Decision Tree
```mermaid
flowchart TD
    Start["Check Predictor Matrix"] --> SVD["Compute Condition Number (kappa)"]
    SVD -->|kappa < 30| LowColl["Well Conditioned: Proceed with OLS / GLM"]
    SVD -->|kappa >= 30| CheckVIF["Inspect Variance Inflation Factors (VIF)"]
    CheckVIF -->|Max VIF < 5| ModerateColl["Acceptable: Regularization Optional"]
    CheckVIF -->|Max VIF >= 10| Action["Action Required"]
    Action --> Goal{"Primary Objective?"}
    Goal -->|Pure Prediction| RegModel["Use Ridge, Elastic Net, or Trees"]
    Goal -->|Causal / Interpretability| Prune["Prune Redundant / Duplicate Features"]
```

---

### Leakage Prevention 5-Point Checklist
1. **Temporal Horizon**: Are all feature inputs recorded strictly prior to the target event timestamp?
2. **Post-Event Audit**: Are any features calculated from downstream transaction records or settlement files?
3. **Pipeline Encapsulation**: Are all scalers, encoders, and selectors contained inside a `Pipeline` refit per fold?
4. **Target Isolation**: Is target $y$ strictly excluded from all unsupervised preprocessing and VIF calculations?
5. **Entity Splitting**: If multiple records exist per user/patient/property, is `GroupKFold` utilized?

---

## 2. 20-Question Self-Assessment Mastery Test

1. **Which condition guarantees the dummy variable trap in OLS?**
   - A) Encoding $K$ categories into $K$ dummies with an intercept.
   - B) Standardizing features to zero mean.
   - C) Using $K-1$ dummies.
   - D) Applying Ridge regression with $\alpha > 0$.
2. **A feature has VIF = 25. What is the $R^2$ of regressing that feature onto all other features?**
   - A) 0.04
   - B) 0.75
   - C) 0.96
   - D) 0.99
3. **Why does Lasso set coefficients strictly to zero while Ridge does not?**
   - A) The $L_2$ norm has singular derivatives at zero.
   - B) The $L_1$ ball has sharp non-differentiable corners along coordinate axes.
   - C) Lasso solves OLS via gradient descent.
   - D) Ridge ignores the correlation matrix.
4. **What is the condition number $\kappa$ threshold above which a design matrix is severely ill-conditioned?**
   - A) $\kappa \ge 1$
   - B) $\kappa \ge 5$
   - C) $\kappa \ge 10$
   - D) $\kappa \ge 30$
5. **What happens when you select the top 10 features using all data before running 5-fold cross-validation?**
   - A) Cross-validation estimates will be pessimistically biased.
   - B) Out-of-fold validation scores will be unrealistically optimistic.
   - C) Feature selection becomes non-deterministic.
   - D) The condition number decreases to zero.
6. **Which feature engineering method preserves continuous wrap-around between 11 PM and midnight?**
   - A) Ordinal integer encoding (0–23).
   - B) Standard scaling.
   - C) Cyclical sine and cosine projection.
   - D) One-hot encoding.
7. **What is the primary danger of using VarianceThreshold on one-hot encoded categorical features?**
   - A) It introduces target leakage.
   - B) It can drop rare but highly predictive indicator features.
   - C) It causes matrix inversion to crash.
   - D) It inflates the condition number.
8. **Why does Pearson correlation fail to detect $y = x^2$ for $x \sim \mathcal{U}(-1, 1)$?**
   - A) Pearson correlation requires scaled data.
   - B) The relationship is non-linear and symmetric, yielding zero linear covariance.
   - C) The variance of $y$ is undefined.
   - D) $x$ and $y$ are statistically independent.
9. **How does Elastic Net behave when two features have correlation $r = 0.99$?**
   - A) It randomly sets one feature to zero.
   - B) It inverts the sign of both features.
   - C) It assigns nearly equal non-zero coefficients to both features.
   - D) It fails to converge.
10. **What is the effect of standard scaling on the condition number $\kappa(X)$?**
    - A) It always increases $\kappa$.
    - B) It eliminates scale-induced artificial ill-conditioning.
    - C) It guarantees $\kappa = 1.0$.
    - D) It has no effect.
11. **Which selection method evaluates candidate features in the presence of all other features?**
    - A) Univariate $f$-regression.
    - B) Sequential Forward Selection.
    - C) Sequential Backward Selection.
    - D) Mutual Information.
12. **In target encoding, what prevents in-sample target memorization?**
    - A) One-hot encoding the target.
    - B) Out-of-fold computation and empirical Bayes smoothing.
    - C) Scaling the target to $[0, 1]$.
    - D) Taking the logarithm of the feature.
13. **What is the consequence of evaluating VIF on a design matrix that includes the target variable?**
    - A) Target leakage is detected automatically.
    - B) Useful predictors are misdiagnosed as collinear redundancies.
    - C) The condition number drops to 1.
    - D) The VIF calculation crashes with zero division.
14. **Why is Permutation Feature Importance preferred over Tree MDI (Mean Decrease Impurity)?**
    - A) Permutation importance runs faster.
    - B) MDI is biased toward high-cardinality features and reflects training fit, while PFI reflects holdout loss.
    - C) Permutation importance eliminates multicollinearity.
    - D) MDI cannot be computed on decision trees.
15. **What does a high Jaccard similarity across cross-validation folds indicate about a feature selector?**
    - A) The model has high bias.
    - B) The feature selector is stable and robust to data resampling.
    - C) The dataset contains zero noise.
    - D) The features are collinear.
16. **How should a ratio feature $x_1 / x_2$ be safely implemented?**
    - A) `x1 / x2`
    - B) `x1 / np.clip(x2, 0, None)`
    - C) `x1 / np.where(np.abs(x2) < eps, eps, x2)`
    - D) `np.log(x1) - np.log(x2)` without checking signs.
17. **What is the primary motivation for Group K-Fold?**
    - A) Balancing class distributions.
    - B) Preventing entity-level leakage across train and validation splits.
    - C) Speeding up computation on large datasets.
    - D) Guaranteeing equal fold sample sizes.
18. **Why does Lasso struggle to select all members of a group of collinear predictors?**
    - A) The $L_1$ penalty is non-convex.
    - B) The objective contour touches the $L_1$ diamond on an axis vertex, selecting one arbitrarily.
    - C) Lasso requires integer targets.
    - D) Lasso is an unsupervised method.
19. **What does a Population Stability Index (PSI) $> 0.25$ indicate in production?**
    - A) Model performance has improved.
    - B) Significant feature drift requiring model retraining or pipeline remediation.
    - C) The target distribution is stationary.
    - D) Zero leakage exists.
20. **Which feature selection algorithm utilizes permuted "shadow features" to establish a statistical significance threshold?**
    - A) Boruta.
    - B) MRMR.
    - C) RFE.
    - D) Forward Stepwise Selection.

---

### Mastery Test Answer Key & Explanations

1. **A** — Encoding $K$ categories with an intercept yields exact linear dependence ($\sum d_k = 1$).
2. **C** — $\text{VIF} = 1/(1 - R^2) \implies 25 = 1/(1 - R^2) \implies 1 - R^2 = 0.04 \implies R^2 = 0.96$.
3. **B** — The non-differentiable sharp corners of the $L_1$ diamond on coordinate axes induce exact zero weights.
4. **D** — $\kappa \ge 30$ indicates moderate-to-severe collinearity; $\kappa \ge 100$ indicates severe ill-conditioning.
5. **B** — Using validation fold target information during selection leaks target data, yielding deceptively high scores.
6. **C** — Sine and cosine project periodic scales onto a continuous unit circle.
7. **B** — A rare category (e.g., luxury penthouse at 0.5% prevalence) has variance $< 0.01$ but may have strong predictive value.
8. **B** — Parabolic symmetry around zero produces zero linear covariance ($\text{Cov}(x, x^2) = 0$).
9. **C** — The strictly convex $L_2$ quadratic penalty in Elastic Net groups collinear features with similar weights.
10. **B** — Scaling eliminates scale-induced artificial ill-conditioning while preserving true collinear dependencies.
11. **C** — SBS begins with all features present, evaluating each in the context of the entire feature set.
12. **B** — Out-of-fold calculations exclude the row's own target, and empirical Bayes smoothing stabilizes sparse levels.
13. **B** — Including $y$ regresses $x_j$ on the response, artificially inflating VIF and misdiagnosing signal as collinearity.
14. **B** — MDI overvalues continuous/high-cardinality noise features and is computed strictly in-sample.
15. **B** — Jaccard index measures overlap of selected sets; high overlap across resamples indicates high stability.
16. **C** — Clamping the denominator to a strictly non-zero threshold ($\epsilon$) prevents IEEE `inf` and `nan`.
17. **B** — Group K-Fold keeps entire entities isolated to prevent identity memorization.
18. **B** — The geometry of the $L_1$ polytope forces sparse corner intersections.
19. **B** — PSI $> 0.25$ indicates substantial distributional drift in live features.
20. **A** — Boruta compares original feature importances against randomized shadow feature distributions.

---

## 3. Summary of Key Takeaways

1. **Features Govern Generalization**: No learning algorithm can compensate for absent information or corrupted representations.
2. **Leakage is Subtle and Fatal**: Target leakage and selection before splitting produce models that fail catastrophically in deployment. Always encapsulate feature engineering in leak-proof pipelines.
3. **Multicollinearity Destabilizes Coefficients**: Redundancy leaves prediction accuracy largely intact but destroys interpretability. Diagnose via Condition Number $\kappa$ and VIF, and remediate using Ridge or Elastic Net.
4. **Select With Purpose**: Use Filter methods for fast initial screening ($p > 10^4$), Embedded methods for joint optimization, and Wrappers when interactions dominate and compute permits.
5. **Stability Matters**: Evaluate whether your selection procedure identifies consistent features or oscillates between collinear proxies across resamples.

---

## 4. Preview of Day 66: Non-Linear Regression, Splines, and GAMs

In Day 66, we transition beyond linear boundaries into non-linear modeling:
- **Piecewise Polynomials & Regression Splines**: Natural cubic splines and B-splines.
- **Generalized Additive Models (GAMs)**: Interpretable non-linear additive modeling $y = \beta_0 + \sum f_j(x_j)$.
- **Tree-Based Regression**: Decision Trees, Random Forests, and Gradient Boosted Trees for automated non-linear feature interaction modeling.
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"Part 10 cells created: {len(c)}")
