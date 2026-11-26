"""part13_challenges_and_interviews.py
Week 11 Day 72 - Part 13:
Section 15: 10 Advanced Practical Challenges & Solutions
Section 16: 40 Senior Technical Interview Q&As
Code Cell 14: Executable Challenge Solutions (Custom OOF Target Encoder & Stability Engine)
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 15 10 Practical Challenges & Solutions
    md_challenges = r"""# Section 15 — Ten Advanced Practical Challenges

These 10 enterprise challenges simulate complex real-world data science problems requiring end-to-end mathematical modeling, architectural discipline, and leakage prevention.

---

### Challenge 1: Multi-Stage Feature Selection Pipeline for Real Estate
- **Business Problem:** A proptech firm collects 85 structural, environmental, and macroeconomic features per property. Overfitting and multicollinearity cause mortgage valuation models to fail stress testing.
- **Objective:** Construct a 3-stage feature selection pipeline (VarianceThreshold $\to$ Mutual Information $\to$ L1 Lasso) that reduces feature count from 85 to 15 while improving 5-fold CV $R^2$.
- **Hint:** Ensure all three stages are encapsulated inside a single scikit-learn `Pipeline`.
- **Solution:** Place `VarianceThreshold(0.01)`, followed by `SelectKBest(mutual_info_regression, k=30)`, followed by `SelectFromModel(LassoCV(cv=5))` in a sequential pipeline.

### Challenge 2: Low-Latency High-Cardinality Churn Prediction
- **Business Problem:** A telecommunications platform must score incoming API requests in $< 2\text{ms}$. One-Hot Encoding 50 territory codes introduces 50 sparse dimensions, violating the latency budget.
- **Objective:** Implement a cross-fitted Target Encoder with empirical Bayes smoothing that compresses territory into a single float column, and verify that inference latency is reduced by $> 70\%$.
- **Solution:** Use `TargetEncoder(smooth="auto", cv=5)` inside `ColumnTransformer`. At prediction time, `.transform()` performs a single $O(1)$ hash table lookup.

### Challenge 3: Pure NumPy Leak-Free Cross-Fitted Target Encoder
- **Business Problem:** A legacy edge device environment cannot install modern scikit-learn versions ($\ge 1.3$) but requires out-of-fold target encoding.
- **Objective:** Write a custom class in NumPy/Pandas that performs $K$-fold cross-fitting during `.fit_transform()` and stores global smoothed mappings for `.transform()`.
- **Solution:** Partition index using `KFold(n_splits=5)`. Compute $\bar{y}_c$ and global $\mu$ on $K-1$ folds, calculate $\text{TE}_{\text{smooth}}$, and populate the out-of-fold slice. Store full training mapping for test inference.

### Challenge 4: Feature Selection Stability Audit Under Severe Collinearity
- **Business Problem:** An algorithmic trading fund discovers that feature selection yields completely disjoint predictors each quarter, destroying portfolio backtests.
- **Objective:** Build an automated stability auditor that computes the pairwise Jaccard index of chosen features across 10 bootstrap resamples.
- **Solution:** Run 10 resamples with `LassoCV`, collect selected non-zero feature sets $S_1, \dots, S_{10}$, and compute mean pairwise Jaccard similarity: $\frac{1}{45} \sum_{i < j} \frac{|S_i \cap S_j|}{|S_i \cup S_j|}$.

### Challenge 5: Polynomial vs. B-Splines Under Boundary Extrapolation
- **Business Problem:** Industrial turbine sensors experience extreme operational temperatures beyond the normal training distribution. Degree-4 polynomials predict catastrophic negative power output!
- **Objective:** Compare Degree-4 polynomial regression against `SplineTransformer(extrapolation='linear')` on out-of-bound test data.
- **Solution:** Splines with linear extrapolation constrain predictions outside $[x_{\min}, x_{\max}]$ to follow the slope of the boundary knots, eliminating runaway polynomial divergence.

### Challenge 6: Sparse Truncated SVD for High-Dimensional Text/Category Embeddings
- **Business Problem:** A retail recommender system has $100,000$ customer rows and $5,000$ one-hot encoded product interaction columns. Dense PCA crashes the server with Out-Of-Memory (OOM).
- **Objective:** Implement `TruncatedSVD(n_components=50)` directly on `scipy.sparse.csr_matrix` and verify that memory usage remains $< 50\text{MB}$.
- **Solution:** Pass the sparse matrix directly to `TruncatedSVD`. Unlike PCA, SVD does not center the matrix, preserving sparsity.

### Challenge 7: Informative Missingness Imputation in Industrial Telemetry
- **Business Problem:** Sensor dropout in chemical reactors correlates directly with impending catalytic failure. Median imputation alone erases this warning signal.
- **Objective:** Implement `SimpleImputer(strategy='median', add_indicator=True)` and demonstrate that a decision tree uses the indicator column to detect failures.
- **Solution:** Tree splits directly on `missing_indicator == 1` to isolate high-risk reactor states.

### Challenge 8: Non-Linear Interaction Discovery with Gradient Boosted Trees
- **Business Problem:** Domain experts hypothesize that temperature and pressure have a non-linear synergistic effect on process yield, but cannot formulate the exact equation.
- **Objective:** Train a shallow `GradientBoostingRegressor(max_depth=3)` and inspect two-way partial dependence plots (PDP) to reveal the interaction surface.
- **Solution:** Two-way PDP exhibits non-parallel contour curves, confirming non-linear multiplicative interaction.

### Challenge 9: Automated Data Leakage Audit Utility
- **Business Problem:** An engineering lead requires an automated CI/CD unit test that verifies feature pipelines do not leak test data.
- **Objective:** Construct a verification utility that feeds synthetic test data with injected anomalous labels and asserts that training pipeline parameters remain identical.
- **Solution:** Record `pipeline.named_steps['scaler'].mean_` before and after transforming test data; assert that parameters are bit-for-bit unchanged.

### Challenge 10: Production Pipeline Serialization & Deployment Verification
- **Business Problem:** A trained feature engineering pipeline must be packaged for microservice deployment via Docker.
- **Objective:** Serialize the complete `ColumnTransformer` + `Model` pipeline using `joblib`, deserialize it in a clean Python session, and verify identical prediction output on new JSON payloads.
- **Solution:** `joblib.dump(pipeline, 'model_pipeline.joblib')` followed by `loaded_pipe = joblib.load('model_pipeline.joblib')`. Assert `np.allclose(pipe.predict(X), loaded_pipe.predict(X))`.
"""
    cells.append(("markdown", md_challenges))

    # Code Cell 14: Executable Challenge Solutions
    code_challenge_impl = """# Code Cell 14: Executable Challenge Solutions (Custom OOF Target Encoder & Stability Engine)
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LassoCV

print("=" * 85)
print("EXECUTING PRACTICAL CHALLENGE SOLUTIONS")
print("=" * 85)

# Challenge 3 Solution: Pure NumPy/Pandas Out-of-Fold Target Encoder with Empirical Smoothing
class CustomOOFSmoothedTargetEncoder(BaseEstimator, TransformerMixin):
    def __init__(self, m_smoothing: float = 10.0, n_splits: int = 5, random_state: int = 42):
        self.m_smoothing = m_smoothing
        self.n_splits = n_splits
        self.random_state = random_state
        self.global_mean_ = 0.0
        self.global_mapping_ = {}
        
    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
        X_df = pd.DataFrame(X).copy()
        col = X_df.columns[0]
        y_vec = np.array(y)
        self.global_mean_ = float(np.mean(y_vec))
        
        # 1. Learn Global Smoothed Mapping for future test sets
        grouped = pd.DataFrame({'cat': X_df[col], 'target': y_vec}).groupby('cat')
        counts = grouped['target'].count()
        means = grouped['target'].mean()
        self.global_mapping_ = ((counts * means + self.m_smoothing * self.global_mean_) / (counts + self.m_smoothing)).to_dict()
        
        # 2. Out-of-Fold Cross-Fitting for Training Set
        oof_encoded = np.zeros(len(X_df))
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)
        
        for tr_idx, val_idx in kf.split(X_df):
            tr_df = pd.DataFrame({'cat': X_df[col].iloc[tr_idx], 'target': y_vec[tr_idx]}).groupby('cat')
            tr_cnt = tr_df['target'].count()
            tr_mean = tr_df['target'].mean()
            tr_prior = float(np.mean(y_vec[tr_idx]))
            
            fold_map = ((tr_cnt * tr_mean + self.m_smoothing * tr_prior) / (tr_cnt + self.m_smoothing)).to_dict()
            oof_encoded[val_idx] = X_df[col].iloc[val_idx].map(fold_map).fillna(tr_prior)
            
        return oof_encoded.reshape(-1, 1)
        
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        X_df = pd.DataFrame(X).copy()
        col = X_df.columns[0]
        encoded = X_df[col].map(self.global_mapping_).fillna(self.global_mean_)
        return encoded.values.reshape(-1, 1)

# Verify Challenge 3 Implementation
mock_cats = pd.DataFrame({'territory': ['T1', 'T2', 'T1', 'T2', 'T3', 'T3', 'T1', 'T2', 'T3', 'T1']})
mock_targets = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 1])

oof_te = CustomOOFSmoothedTargetEncoder(m_smoothing=5.0, n_splits=2, random_state=GLOBAL_SEED)
encoded_train = oof_te.fit_transform(mock_cats, mock_targets)
encoded_test = oof_te.transform(pd.DataFrame({'territory': ['T1', 'T_UNSEEN']}))

print("1. Challenge 3 Verified: Custom OOF Target Encoder")
print(f"   Global Target Mean Prior: {oof_te.global_mean_:.2f}")
print(f"   Encoded Training Sample (First 4 rows): {encoded_train[:4].ravel()}")
print(f"   Encoded Test Sample (T1 and Unseen):     {encoded_test.ravel()} (Unseen falls back to prior)")
print("-" * 85)

# Challenge 4 Solution: Automated Feature Selection Stability Auditor
np.random.seed(GLOBAL_SEED)
X_audit = np.random.normal(0, 1, (200, 15))
# Inject collinearity between features 0 and 1
X_audit[:, 1] = X_audit[:, 0] * 0.95 + np.random.normal(0, 0.05, 200)
y_audit = 3.0 * X_audit[:, 0] + 2.0 * X_audit[:, 4] + np.random.normal(0, 1, 200)

selected_bootstrap_sets = []
for b in range(5):
    boot_idx = np.random.choice(len(X_audit), size=len(X_audit), replace=True)
    lasso = LassoCV(cv=3, random_state=GLOBAL_SEED + b).fit(X_audit[boot_idx], y_audit[boot_idx])
    selected = set(np.where(np.abs(lasso.coef_) > 1e-3)[0])
    selected_bootstrap_sets.append(selected)

jaccards = []
for i in range(len(selected_bootstrap_sets)):
    for j in range(i + 1, len(selected_bootstrap_sets)):
        s1, s2 = selected_bootstrap_sets[i], selected_bootstrap_sets[j]
        jaccards.append(len(s1 & s2) / max(len(s1 | s2), 1))

print("2. Challenge 4 Verified: Feature Selection Stability Auditor")
print(f"   Pairwise Jaccard Stability across 5 Bootstrap Trials: {np.mean(jaccards):.4f}")
print(f"   Features Selected in All Trials: {set.intersection(*selected_bootstrap_sets)}")
print("=" * 85)
"""
    cells.append(("code", code_challenge_impl))

    # Markdown Cell 2: Section 16 40 Senior Technical Interview Q&As
    md_interviews = r"""# Section 16 — Forty Senior Technical Interview Questions & Answers

These questions and comprehensive explanations reflect the highest standards expected in senior machine learning engineering and data science interviews.

---

### Questions 1–10: Fundamentals & Representation
1. **Q: Why does scaling features impact distance-based algorithms and linear regularizers, but not decision trees?**  
   **A:** Distance-based algorithms (k-NN, SVMs) calculate Euclidean metrics $\sum (x_{1j} - x_{2j})^2$, which are dominated by large-scale features. L1/L2 penalties ($\lambda \|\mathbf{w}\|$) penalize all coefficients uniformly, disproportionately shrinking unscaled features. Decision trees evaluate split conditions $x_j \le \theta$ using monotonic rank ordering, which is completely invariant to linear scaling.
2. **Q: Explain the difference between Feature Construction and Feature Extraction.**  
   **A:** Feature construction explicitly defines new dimensions from domain logic ($A \times B$, ratios), retaining interpretability. Feature extraction transforms the entire matrix into a lower-dimensional latent space (PCA, SVD) where new features are linear combinations of all original inputs, losing individual interpretability.
3. **Q: What is the Curse of Dimensionality, and how does it manifest in nearest-neighbor search?**  
   **A:** As dimensionality $p \to \infty$, the volume of hyperspace grows exponentially. Data points become isolated, and the ratio of the distance to the nearest neighbor versus the farthest neighbor converges to $1.0$, rendering distance metrics uniform and uninformative.
4. **Q: Why is feature engineering still critical when using deep learning for tabular data?**  
   **A:** Tabular data lacks spatial or temporal translational invariance. High-order domain relationships (e.g. debt-to-income, chemical stoichiometry) require massive sample sizes for neural nets to discover from scratch, whereas explicit feature representations provide inductive biases that improve sample efficiency.
5. **Q: What is the risk of using $x_1 / x_2$ without guardrails?**  
   **A:** If $x_2 = 0$, division yields `inf` or `NaN`, crashing numerical solvers. In production, always protect the denominator using $\max(x_2, \epsilon)$ where $\epsilon > 0$.
6. **Q: How does Yeo-Johnson extend the Box-Cox transformation?**  
   **A:** Box-Cox is strictly defined for strictly positive data ($x > 0$). Yeo-Johnson uses a modified piecewise power function that operates on zero and negative real numbers.
7. **Q: Explain Runge's Phenomenon in polynomial regression.**  
   **A:** When fitting high-degree global polynomials, the interpolation curve exhibits extreme, wild oscillations near the edges of the interval. Splines resolve this by using localized piecewise polynomials.
8. **Q: When should continuous variables be discretized via binning?**  
   **A:** Binning should be used when domain policy dictates discrete step thresholds (e.g. credit score tiers, age brackets) or when non-linear step responses exist. It should be avoided otherwise because it discards within-bin continuous variance.
9. **Q: What is Preprocessing Data Leakage?**  
   **A:** Computing transformation parameters (mean, standard deviation, quantiles, imputer values) on the combined dataset before partitioning into train and test splits, leaking holdout statistics into training inputs.
10. **Q: How do scikit-learn `Pipeline` and `ColumnTransformer` prevent leakage?**  
    **A:** During cross-validation, `.fit()` is invoked strictly on the training fold, and `.transform()` is applied to the validation fold, guaranteeing that validation statistics never influence transformation parameters.

---

### Questions 11–20: Advanced Categorical Feature Engineering
11. **Q: When should One-Hot Encoding be avoided in favor of Target Encoding?**  
    **A:** When categorical cardinality is high ($K > 20$). One-Hot Encoding explodes matrix width, introduces severe sparsity, and slows tree splits. Target Encoding condenses the signal into a single 1D column.
12. **Q: Why is naive Target Encoding dangerous for rare categories?**  
    **A:** If a category appears only once ($n_c = 1$), its encoded value is $y_i$. A tree splits on this value, perfectly memorizing the target label without learning a generalizable association.
13. **Q: State the formula for Empirical Bayes Smoothed Target Encoding.**  
    **A:** $\text{TE}_{\text{smooth}}(c) = \frac{n_c \bar{y}_c + m \mu}{n_c + m}$, where $n_c$ is category count, $\bar{y}_c$ is category target mean, $\mu$ is global target mean, and $m$ is smoothing strength.
14. **Q: Explain the Out-of-Fold (Cross-Fitting) protocol for training target encodings.**  
    **A:** The training set is split into $K$ folds. For each fold $k$, target statistics are computed on the remaining $K-1$ folds and applied to fold $k$. This prevents any row from using its own label in its encoding.
15. **Q: What is the risk of using Ordinal Encoding on nominal variables like `Payment Method`?**  
    **A:** It imposes an arbitrary linear ordering ($1 < 2 < 3$) and distance metric ($3 - 2 = 2 - 1$), forcing linear models and distance metrics to assume false physical relationships.
16. **Q: How should a production pipeline handle previously unseen categorical levels?**  
    **A:** Configure `OneHotEncoder(handle_unknown='ignore')` to encode unseen levels as all zeros; for Target Encoding, fall back to the global training target prior $\mu$.
17. **Q: What is Frequency / Count Encoding, and what assumption does it make?**  
    **A:** It replaces each category with its empirical sample frequency $n_c / N$. It assumes that the rarity or popularity of a category carries predictive signal (e.g. rare device models in fraud detection).
18. **Q: What is Rare-Category Grouping?**  
    **A:** Consolidating infrequent categories (e.g. $< 2\%$ prevalence) into a unified `'Other'` category to prevent high-variance noisy splits.
19. **Q: Can target encoding be applied to multiclass classification?**  
    **A:** Yes; create $C$ separate target encoding columns, where column $c$ represents the one-vs-rest empirical probability $P(y = c \mid x)$.
20. **Q: Does Target Encoding change model interpretability?**  
    **A:** Yes; coefficients in linear models become directly interpretable as the sensitivity of log-odds to shifts in conditional target expectation.

---

### Questions 21–30: Feature Selection & Stability
21. **Q: Distinguish between Filter, Wrapper, and Embedded feature selection methods.**  
    **A:** Filters use statistical metrics (Variance, Mutual Information) independent of models; Wrappers iteratively evaluate feature subsets using a model (RFE, SFS); Embedded methods perform selection as part of the model's loss optimization (Lasso L1).
22. **Q: Why does L1 regularization produce sparse models while L2 does not?**  
    **A:** The L1 constraint ball is a diamond with sharp corners on the coordinate axes. The elliptical contours of the least-squares loss typically intersect the L1 ball at a corner, forcing non-relevant weights exactly to zero.
23. **Q: What is the difference between Linear F-Test and Mutual Information?**  
    **A:** The F-test measures linear correlation ($y = \beta x$). Mutual Information measures entropy reduction and captures arbitrary non-linear and non-monotonic relationships (e.g. $y = x^2$).
24. **Q: Why is Tree Impurity (MDI) importance biased, and what is the preferred alternative?**  
    **A:** MDI favors continuous features and high-cardinality categoricals because they offer more split points. The gold-standard alternative is Permutation Importance on held-out validation data.
25. **Q: Define Feature Selection Stability.**  
    **A:** The degree of consistency in the subsets of features chosen by a selection algorithm across different data samples or cross-validation folds, measured via the Jaccard similarity index.
26. **Q: How does multicollinearity affect Recursive Feature Elimination (RFE)?**  
    **A:** With collinear features ($r > 0.95$), the model may arbitrarily drop one feature in early iterations due to minor sampling fluctuations, leading to unstable feature sets across folds.
27. **Q: What is Variance Thresholding, and why must it be applied before standardization?**  
    **A:** It removes features with $\sigma^2 < \epsilon$. If features are standardized first, all features have $\sigma^2 = 1.0$, rendering the threshold useless.
28. **Q: When is Sequential Forward Selection (SFS) preferred over RFE?**  
    **A:** SFS is model-agnostic and works with any estimator (even those without `coef_` or `feature_importances_`), and is computationally cheaper when selecting a small number of features ($K \ll P$).
29. **Q: Why is feature selection on the entire dataset before cross-validation considered fraud?**  
    **A:** It leaks the relationship between features and the target labels of the validation folds into the selection algorithm, generating false positive signals on pure noise.
30. **Q: How does feature selection impact model inference latency?**  
    **A:** Pruning $70\%$ of features directly reduces serialization payloads, database query overhead, transformer computation, and model matrix multiplication time.

---

### Questions 31–40: Dimensionality Reduction, PCA & Pipelines
31. **Q: What is the optimization objective of Principal Component Analysis?**  
    **A:** Maximize the variance of the projected data $\mathbf{w}_1^T \mathbf{\Sigma} \mathbf{w}_1$ subject to $\|\mathbf{w}_1\|_2 = 1$, which equates to finding the eigenvectors of the covariance matrix.
32. **Q: Why must data be mean-centered before PCA?**  
    **A:** Without mean-centering, the first component simply points from the origin to the center of mass of the data, rather than aligning with the axis of maximum variance.
33. **Q: What is a Scree Plot, and how is it used?**  
    **A:** A plot of eigenvalues or explained variance ratio against component index. The "elbow" indicates the point where additional components capture primarily noise.
34. **Q: What is Reconstruction Error in PCA?**  
    **A:** The mean squared error between the original standardized matrix and the reconstructed matrix: $\frac{1}{N} \|\mathbf{X} - \mathbf{Z}_K \mathbf{W}_K^T\|_F^2 = \sum_{j = K+1}^p \lambda_j$.
35. **Q: Why should t-SNE and UMAP not be used as feature extractors for supervised learning?**  
    **A:** They do not learn parametric projection functions that can cleanly transform new out-of-sample test instances, and their loss functions distort global densities.
36. **Q: How does Truncated SVD differ from PCA?**  
    **A:** Truncated SVD computes singular vectors directly on $\mathbf{X}$ without subtracting the mean, allowing it to preserve the memory efficiency of SciPy sparse matrices.
37. **Q: What is the risk of selecting PCA component count based on the 95% explained variance heuristic?**  
    **A:** High variance can represent high-magnitude noise. The target $y$ may correlate with a subtle, low-variance component that gets discarded under a strict $95\%$ variance cutoff.
38. **Q: What is the difference between `fit_transform()` and `transform()` in a pipeline?**  
    **A:** `.fit_transform()` learns parameters on the training partition and applies the transformation; `.transform()` applies the frozen learned parameters to validation or test data without updating them.
39. **Q: How do you serialize a pipeline for production deployment?**  
    **A:** Use `joblib.dump(pipeline, 'model_pipeline.joblib')`. In production microservices, load via `joblib.load()` and invoke `.predict(json_df)`.
40. **Q: If an engineered feature harms cross-validation score, what diagnostic steps should you take?**  
    **A:** Audit correlation with existing features (multicollinearity), check for extreme outliers introduced by division or exponentiation, verify that denominator was not zero, and test if non-linear trees are splitting unnecessarily on noisy derived columns.
"""
    cells.append(("markdown", md_interviews))

    return cells
