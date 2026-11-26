"""part12_exercises_and_solutions.py
Week 11 Day 72 - Part 12:
Section 13: 50 Practical Exercises Across 4 Difficulty Levels
Section 14: Complete Standalone Solutions to all 50 Exercises
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 13 50 Exercises
    md_exercises = r"""# Section 13 — Fifty Practical Hands-On Exercises

The following 50 exercises are partitioned across four progressive cognitive tiers to cement theoretical understanding, coding mastery, diagnostic rigor, and professional engineering judgment.

---

### Level 1: Conceptual Understanding (Exercises 1–10)
1. **Exercise 1:** Define raw, derived, interaction, and latent features with a concrete healthcare example.
2. **Exercise 2:** Explain why an unregularized linear regression model cannot learn the XOR boundary in raw 2D coordinate space.
3. **Exercise 3:** Distinguish between feature construction (engineering) and feature selection (pruning) in terms of matrix dimensionality.
4. **Exercise 4:** Define preprocessing data leakage and explain why fitting `StandardScaler` on the entire dataset inflates validation metrics.
5. **Exercise 5:** Explain the difference between Box-Cox and Yeo-Johnson transformations regarding the support domain of $x$.
6. **Exercise 6:** When does a missing value indicator ($I_{\text{missing}}$) contain valuable predictive information?
7. **Exercise 7:** Why does Mean Decrease in Impurity (MDI) in tree ensembles artificially favor high-cardinality categorical features?
8. **Exercise 8:** Explain why PCA directions with the largest eigenvalues do not necessarily correspond to the most predictive directions for a target $y$.
9. **Exercise 9:** Formulate the multiset combinatorial formula for polynomial feature expansion of $p$ features to degree $d$.
10. **Exercise 10:** State the Empirical Bayes smoothed target encoding formula and explain the mathematical role of smoothing parameter $m$.

---

### Level 2: Implementation & Mechanics (Exercises 11–25)
11. **Exercise 11:** Write a Python function to compute a division-by-zero protected ratio feature $x_1 / x_2$ using `np.maximum`.
12. **Exercise 12:** Construct a scikit-learn `Pipeline` combining `SimpleImputer(add_indicator=True)` and `RobustScaler`.
13. **Exercise 13:** Implement an outlier clipping function using training-estimated IQR boundaries: $[Q_1 - 1.5 \cdot \text{IQR}, Q_3 + 1.5 \cdot \text{IQR}]$.
14. **Exercise 14:** Apply `PowerTransformer(method='yeo-johnson')` to a feature containing positive and negative values and report skewness reduction.
15. **Exercise 15:** Use `KBinsDiscretizer` to convert continuous customer age into 5 quantile-based discrete intervals.
16. **Exercise 16:** Implement a custom frequency encoder that replaces categorical levels with their relative training sample proportions.
17. **Exercise 17:** Group rare categories with training frequency $< 3\%$ into an `'Other'` category without test set leakage.
18. **Exercise 18:** Configure scikit-learn's `OneHotEncoder` to ignore unseen categories during test inference without raising runtime errors.
19. **Exercise 19:** Implement a 5-fold cross-fitted target encoder using `TargetEncoder(smooth="auto", cv=5)`.
20. **Exercise 20:** Filter invariant features from a numerical matrix using `VarianceThreshold(threshold=0.01)`.
21. **Exercise 21:** Compute the pairwise Pearson correlation matrix and identify all feature pairs with $|r| > 0.85$.
22. **Exercise 22:** Rank features using `SelectKBest` with `mutual_info_regression` on a non-linear dataset.
23. **Exercise 23:** Fit an L1 Lasso model across multiple $\alpha$ values and identify the features whose coefficients shrink to zero first.
24. **Exercise 24:** Compute validation permutation importance scores for a Random Forest using `permutation_importance`.
25. **Exercise 25:** Construct a degree-2 polynomial expansion with `interaction_only=True` to exclude squared main effects.

---

### Level 3: Advanced Analysis & Diagnostics (Exercises 26–40)
26. **Exercise 26:** Prove mathematically that Mean-Centering is required for PCA eigenvectors to represent directions of maximum variance.
27. **Exercise 27:** Demonstrate how `SplineTransformer` avoids the boundary oscillations (Runge's phenomenon) of high-degree global polynomials.
28. **Exercise 28:** Compute the Jaccard similarity index of selected feature subsets across 5 cross-validation folds to measure selection stability.
29. **Exercise 29:** Compare the memory footprint of a dense One-Hot Encoded matrix vs. a compressed SciPy CSR sparse matrix for 1,000 categories.
30. **Exercise 30:** Demonstrate why evaluating feature selection before cross-validation produces optimistic validation scores on pure random noise.
31. **Exercise 31:** Compare reconstruction MSE across $K \in [1, 2, 3, 4, 5]$ PCA principal components on standardized data.
32. **Exercise 32:** Implement a leak-free target encoder in pure NumPy using an explicit out-of-fold loop.
33. **Exercise 33:** Evaluate when `RobustScaler` outperforms `StandardScaler` for a Ridge regressor trained on data with Cauchy heavy tails.
34. **Exercise 34:** Analyze the correlation between model-based tree importances and permutation importances on high-cardinality data.
35. **Exercise 35:** Tune the number of retained PCA components $K$ using `GridSearchCV` over a cross-validated classifier.
36. **Exercise 36:** Construct an interaction term between a continuous variable and a binary encoded categorical variable (e.g. Area $\times$ IsLuxury).
37. **Exercise 37:** Evaluate the performance impact of dropping collinear features ($|r| > 0.90$) on a Linear Regression vs. a Random Forest.
38. **Exercise 38:** Build a `ColumnTransformer` that applies Yeo-Johnson to skewed columns, One-Hot to low-cardinality, and Target Encoding to high-cardinality.
39. **Exercise 39:** Demonstrate Truncated SVD on a non-centered sparse matrix and compare its runtime against dense PCA.
40. **Exercise 40:** Measure the training and inference latency of a linear model with 10 engineered features vs. an unengineered 500-tree Random Forest.

---

### Level 4: Professional Challenges (Exercises 41–50)
41. **Exercise 41:** Design a complete, leakage-safe feature engineering pipeline for real estate valuation that optimizes test RMSE.
42. **Exercise 42:** Construct a customer churn pipeline combining missingness indicators, cross-fitted target encoding, and mutual information selection.
43. **Exercise 43:** Build an automated feature selection stability audit utility that flags collinear instability across folds.
44. **Exercise 44:** Implement a custom Scikit-Learn transformer that engineers domain ratios with safe division guards and clone compatibility.
45. **Exercise 45:** Formulate an experiment demonstrating the exact point of feature explosion where polynomial degree hurts generalization.
46. **Exercise 46:** Build a multi-stage feature selection pipeline combining VarianceThreshold $\to$ Mutual Information $\to$ L1 Lasso.
47. **Exercise 47:** Compare PCA feature extraction against Mutual Information feature selection under a strict constraint of retaining exactly 5 dimensions.
48. **Exercise 48:** Formulate a production sign-off audit verifying that zero feature transformations depend on test set distribution statistics.
49. **Exercise 49:** Implement a trailing-window rolling feature extractor for sequential data that rigorously prevents look-ahead leakage.
50. **Exercise 50:** Conduct an end-to-end benchmark proving that an engineered linear model achieves higher test ROC-AUC than a baseline non-linear tree model.
"""
    cells.append(("markdown", md_exercises))

    # Markdown Cell 2: Section 14 Complete Solutions to 50 Exercises
    md_solutions = r"""# Section 14 — Solutions to the 50 Practical Exercises

---

### Solutions: Level 1 Conceptual Understanding (1–10)
* **Exercise 1 Solution:**
  - *Raw:* Measured systolic blood pressure ($140\text{ mmHg}$).
  - *Derived:* Mean Arterial Pressure $\text{MAP} = \frac{2}{3}\text{DBP} + \frac{1}{3}\text{SBP}$.
  - *Interaction:* $\text{Age} \times \text{Blood Pressure}$ (hypertension risk compounds with vascular aging).
  - *Latent:* First principal component of a 12-lead ECG waveform voltage matrix.
* **Exercise 2 Solution:** The XOR classification problem is linearly non-separable in $\mathbb{R}^2$. A linear decision boundary is defined by $\mathbf{w}^T \mathbf{x} + b = 0$. Since XOR requires two opposing diagonal half-spaces, no single hyperplane can isolate the positive labels without non-linear basis transformation (e.g. adding $x_1 x_2$).
* **Exercise 3 Solution:** Feature construction expands dimensionality ($\mathbb{R}^p \to \mathbb{R}^{p+k}$), increasing hypothesis space expressiveness; feature selection reduces dimensionality ($\mathbb{R}^{p+k} \to \mathbb{R}^m$ where $m < p+k$), reducing estimator variance and pruning noise.
* **Exercise 4 Solution:** Preprocessing leakage occurs when $\mu_{\text{full}}$ and $\sigma_{\text{full}}$ computed over the entire dataset inform the scaling of validation folds. The validation set is no longer an independent estimate of out-of-sample data, yielding optimistic metrics.
* **Exercise 5 Solution:** Box-Cox requires strictly positive inputs ($x > 0$); Yeo-Johnson supports all continuous real values ($x \in \mathbb{R}$) including zero and negative numbers.
* **Exercise 6 Solution:** When data is Missing Not at Random (MNAR). For example, unpopulated credit inquiries or skipped diagnostic tests often indicate deliberate omission or clinical irrelevance, serving as a powerful predictive flag.
* **Exercise 7 Solution:** Tree algorithms split on features that maximize variance/impurity reduction. High-cardinality categorical features and continuous noise have many unique candidate split points, giving them vastly more opportunities to find accidental impurity drops.
* **Exercise 8 Solution:** PCA is completely unsupervised; it identifies directions of maximum input variance $\operatorname{Var}(\mathbf{X} \mathbf{w})$. If the variance is driven by high-magnitude background noise while the target $y$ correlates with a subtle, low-variance signal, PCA will discard the predictive signal.
* **Exercise 9 Solution:** $\text{Total Features} = \binom{p + d}{d} - 1 = \frac{(p+d)!}{p! \, d!} - 1$.
* **Exercise 10 Solution:** $\text{TE}_{\text{smooth}}(c) = \frac{n_c \bar{y}_c + m \mu}{n_c + m}$. The smoothing parameter $m$ acts as a pseudo-count of prior observations. When category count $n_c \ll m$, the estimate shrinks toward the global population mean $\mu$; when $n_c \gg m$, it converges to the empirical category mean $\bar{y}_c$.

---

### Solutions: Level 2 Implementation & Mechanics (11–25)
* **Exercise 11 Solution:**
  ```python
  def safe_ratio(num, denom, eps=1e-6):
      return num / np.maximum(denom, eps)
  ```
* **Exercise 12 Solution:**
  ```python
  pipe_num = Pipeline([
      ('imp', SimpleImputer(strategy='median', add_indicator=True)),
      ('scaler', RobustScaler())
  ])
  ```
* **Exercise 13 Solution:**
  ```python
  def clip_iqr_bounds(X_train, X_test, k=1.5):
      q25, q75 = np.percentile(X_train, [25, 75], axis=0)
      iqr = q75 - q25
      lower, upper = q25 - (k * iqr), q75 + (k * iqr)
      return np.clip(X_train, lower, upper), np.clip(X_test, lower, upper)
  ```
* **Exercise 14 Solution:**
  ```python
  pt = PowerTransformer(method='yeo-johnson')
  X_trans = pt.fit_transform(X_raw)
  skew_reduction = skew(X_raw) - skew(X_trans)
  ```
* **Exercise 15 Solution:**
  ```python
  kbd = KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='quantile')
  age_binned = kbd.fit_transform(df[['age']])
  ```
* **Exercise 16 Solution:**
  ```python
  class FrequencyEncoder:
      def fit(self, s):
          self.mapping_ = s.value_counts(normalize=True).to_dict()
          return self
      def transform(self, s):
          return s.map(self.mapping_).fillna(0.0)
  ```
* **Exercise 17 Solution:**
  ```python
  def group_rare(s_train, s_test, thresh=0.03):
      freq = s_train.value_counts(normalize=True)
      keep = freq[freq >= thresh].index
      return s_train.apply(lambda x: x if x in keep else 'Other'), s_test.apply(lambda x: x if x in keep else 'Other')
  ```
* **Exercise 18 Solution:**
  ```python
  ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  ```
* **Exercise 19 Solution:**
  ```python
  te = TargetEncoder(smooth='auto', cv=5, random_state=42)
  X_train_enc = te.fit_transform(X_train[['cat']], y_train)
  X_test_enc = te.transform(X_test[['cat']])
  ```
* **Exercise 20 Solution:**
  ```python
  vt = VarianceThreshold(threshold=0.01)
  X_filtered = vt.fit_transform(X_unscaled)
  ```
* **Exercise 21 Solution:**
  ```python
  corr = df.corr().abs()
  high_corr = [(c1, c2) for c1 in corr.columns for c2 in corr.columns if c1 < c2 and corr.loc[c1, c2] > 0.85]
  ```
* **Exercise 22 Solution:**
  ```python
  selector = SelectKBest(score_func=mutual_info_regression, k=5)
  X_top = selector.fit_transform(X, y)
  ```
* **Exercise 23 Solution:**
  ```python
  lasso = Lasso(alpha=1.0).fit(X_scaled, y)
  zeroed_features = [col for col, c in zip(feature_names, lasso.coef_) if abs(c) < 1e-5]
  ```
* **Exercise 24 Solution:**
  ```python
  perm = permutation_importance(rf, X_val, y_val, n_repeats=5, random_state=42)
  mean_drop = perm.importances_mean
  ```
* **Exercise 25 Solution:**
  ```python
  poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
  X_inter = poly.fit_transform(X)
  ```

---

### Solutions: Level 3 Advanced Analysis & Diagnostics (26–40)
* **Exercise 26 Solution:** The sample covariance matrix is defined as $\mathbf{\Sigma} = \frac{1}{N} \sum (\mathbf{x}_i - \boldsymbol{\mu})(\mathbf{x}_i - \boldsymbol{\mu})^T$. If data is not mean-centered ($\boldsymbol{\mu} \ne \mathbf{0}$), $\frac{1}{N} \mathbf{X}^T \mathbf{X}$ computes raw second moments rather than central covariances, aligning the first component with the data mean vector rather than the axis of maximum variance.
* **Exercise 27 Solution:** Global polynomials use global powers $x^d$, so changes in one region cause oscillations throughout the domain (especially near boundaries). B-splines use compact, localized basis functions with non-zero support only between adjacent knots, preventing distant boundary swings.
* **Exercise 28 Solution:**
  ```python
  def cv_stability(selected_lists):
      sims = []
      for i in range(len(selected_lists)):
          for j in range(i + 1, len(selected_lists)):
              s1, s2 = set(selected_lists[i]), set(selected_lists[j])
              sims.append(len(s1 & s2) / len(s1 | s2))
      return np.mean(sims)
  ```
* **Exercise 29 Solution:** For $N = 100,000$ and $K = 1,000$: A dense float64 matrix requires $100,000 \times 1,000 \times 8 \text{ bytes} = 800\text{ MB}$. A SciPy CSR sparse matrix stores only non-zero entries (1 per row): $100,000 \times 8 \text{ bytes} \approx 0.8\text{ MB}$ (a $1,000\times$ memory reduction!).
* **Exercise 30 Solution:** With $N=100$ and $P=1,000$ random noise features, pure chance will yield several features with sample correlation $|r| > 0.35$ with $y$. Selecting the top features globally before CV tests the model on spurious correlations already known to correlate with the holdout labels.
* **Exercise 31 Solution:**
  ```python
  for k in range(1, 6):
      pca = PCA(n_components=k).fit(X_std)
      recon = pca.inverse_transform(pca.transform(X_std))
      print(k, np.mean((X_std - recon)**2))
  ```
* **Exercise 32 Solution:**
  ```python
  oof_te = np.zeros(len(df))
  kf = KFold(n_splits=5, shuffle=True, random_state=42)
  for tr, val in kf.split(df):
      means = df.iloc[tr].groupby('cat')['y'].mean()
      oof_te[val] = df.iloc[val]['cat'].map(means).fillna(df.iloc[tr]['y'].mean())
  ```
* **Exercise 33 Solution:** Cauchy distributions have undefined theoretical variance and produce extreme outliers. `StandardScaler` normalizes by sample standard deviation $\sigma$, which is dominated by the outlier; `RobustScaler` scales by interquartile range (IQR), which remains invariant to extreme tail values.
* **Exercise 34 Solution:** On high-cardinality features, tree impurity (MDI) produces high importance scores due to numerous opportunistic split opportunities; permutation importance reveals near-zero importance because shuffling the column on validation data produces no drop in generalization score.
* **Exercise 35 Solution:**
  ```python
  pipe = Pipeline([('scaler', StandardScaler()), ('pca', PCA()), ('clf', LogisticRegression())])
  grid = GridSearchCV(pipe, {'pca__n_components': [2, 5, 10, 15]}, cv=5).fit(X, y)
  ```
* **Exercise 36 Solution:**
  ```python
  df['area_x_luxury'] = df['area_sqft'] * df['is_luxury'].astype(int)
  ```
* **Exercise 37 Solution:** Linear Regression experiences large variance inflation with collinear features; dropping $|r| > 0.90$ features stabilizes coefficients without reducing $R^2$. Random Forest naturally distributes split criteria across collinear features, so dropping one often causes minimal change.
* **Exercise 38 Solution:**
  ```python
  ct = ColumnTransformer([
      ('skewed', PowerTransformer(method='yeo-johnson'), ['dist']),
      ('low_cat', OneHotEncoder(handle_unknown='ignore'), ['contract']),
      ('high_cat', TargetEncoder(cv=5), ['territory'])
  ])
  ```
* **Exercise 39 Solution:** TruncatedSVD operates directly on `scipy.sparse.csr_matrix` via randomized Lanczos iteration without ever calculating dense $\mathbf{X} - \boldsymbol{\mu}$, executing in seconds where dense PCA crashes with memory exhaustion.
* **Exercise 40 Solution:** Linear model inference with 10 features requires a single vector dot product ($\approx 10$ multiplications, $< 1\mu\text{s}$). A 500-tree Random Forest with depth 12 evaluates up to $6,000$ sequential conditional jumps, requiring $15\text{ms}$ to $50\text{ms}$.

---

### Solutions: Level 4 Professional Challenges (41–50)
* **Exercise 41 Solution:** Build a unified `Pipeline` with `ColumnTransformer` (median impute + robust scale for skewed housing specs; target encode neighborhoods with smoothing $m=20$; include area $\times$ quality interaction; evaluate via 5-fold CV).
* **Exercise 42 Solution:** Pipeline architecture: SimpleImputer(add_indicator=True) on spend $\to$ One-Hot on contract $\to$ TargetEncoder(cv=5) on territory $\to$ SelectKBest(mutual_info, k=8) $\to$ LogisticRegression.
* **Exercise 43 Solution:** Run an outer 5-fold loop, execute RFE or Lasso inside each fold, compute pairwise Jaccard index between chosen feature sets, and output an automated stability score $\in [0, 1]$.
* **Exercise 44 Solution:** Subclass `BaseEstimator` and `TransformerMixin`, implement `fit(X, y)` to record column indices, and implement `transform(X)` returning safe ratios with `np.maximum(denom, 1e-6)`.
* **Exercise 45 Solution:** Sweep polynomial degree $d \in [1, 2, 3, 4, 5]$ using 5-fold CV with Ridge($\alpha=1.0$). Generalization peaks at $d=2$ and degrades sharply at $d \ge 4$ due to Runge's phenomenon.
* **Exercise 46 Solution:**
  ```python
  multi_select_pipe = Pipeline([
      ('vt', VarianceThreshold(0.01)),
      ('mi', SelectKBest(mutual_info_regression, k=15)),
      ('lasso', SelectFromModel(LassoCV(cv=5)))
  ])
  ```
* **Exercise 47 Solution:** Compare `Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=5)), ('est', model)])` vs `Pipeline([('scaler', StandardScaler()), ('sel', SelectKBest(k=5)), ('est', model)])` using cross-validation. Selection retains interpretability; PCA captures shared global variance.
* **Exercise 48 Solution:** Verify that all preprocessors, encoders, and scalers are instantiated inside `Pipeline` objects, that no global dataset transformation occurs prior to `train_test_split()`, and that the test set is touched only via `.predict()` or `.score()`.
* **Exercise 49 Solution:** Ensure all rolling feature calculations use explicit `.shift(1)` to lag the window: `df['lagged_roll'] = df['metric'].shift(1).rolling(window=14).mean()`.
* **Exercise 50 Solution:** By providing explicit physical interaction terms ($0.5 \times m \times v^2$ or Area $\times$ Quality) and B-spline non-linear bases, a simple Ridge linear model achieves $R^2 = 0.94$, outperforming a baseline Decision Tree ($R^2 = 0.81$) that struggles to approximate smooth curved manifolds.
"""
    cells.append(("markdown", md_solutions))

    return cells
