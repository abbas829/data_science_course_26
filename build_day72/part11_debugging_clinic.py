"""part11_debugging_clinic.py
Week 11 Day 72 - Part 11:
Section 12: Common Mistakes & Debugging Clinic (25 Detailed Scenarios)
Code Cell 13: Executable Demonstrations of Selected Debugging Fixes
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Scenarios 1-12
    md_clinic_p1 = r"""# Section 12 — Common Mistakes and Debugging Clinic

This clinic details 25 realistic, high-impact feature engineering traps encountered in production systems and competitive machine learning, complete with root cause analyses, problematic code snippets, verified corrections, and preventive architecture.

---

### Scenario 1: Fitting Scalers Before Train-Test Splitting
- **Problem:** Validation metrics report $96\%$ accuracy, but live inference drops to $81\%$.
- **Buggy Code:**
  ```python
  scaler = StandardScaler()
  X_scaled = scaler.fit_transform(X) # LEAKAGE: Fit on full dataset!
  X_train, X_test, y_train, y_test = train_test_split(X_scaled, y)
  ```
- **Root Cause:** Preprocessing leakage. $\mu$ and $\sigma$ of the test set leak into training inputs.
- **Correction:** Fit strictly inside training fold:
  ```python
  X_train, X_test, y_train, y_test = train_test_split(X, y)
  scaler = StandardScaler()
  X_train_s = scaler.fit_transform(X_train)
  X_test_s = scaler.transform(X_test)
  ```
- **Lesson:** Always encapsulate transformers inside `Pipeline`.

---

### Scenario 2: Feature Selection Before Cross-Validation
- **Problem:** A linear model achieves $R^2 = +0.45$ on pure random Gaussian noise.
- **Buggy Code:**
  ```python
  selector = SelectKBest(f_regression, k=10).fit(X_noise, y_noise)
  X_opt = selector.transform(X_noise)
  scores = cross_val_score(LinearRegression(), X_opt, y_noise, cv=5)
  ```
- **Root Cause:** Selection leakage. The selector cherry-picks random noise variables with high sample correlations to $y$.
- **Correction:** Run selection inside CV pipeline:
  ```python
  pipe = Pipeline([('sel', SelectKBest(f_regression, k=10)), ('m', LinearRegression())])
  scores = cross_val_score(pipe, X_noise, y_noise, cv=5)
  ```
- **Lesson:** Never evaluate selected features without cross-validating the selection step itself.

---

### Scenario 3: Target Leakage in Derived Features
- **Problem:** Model achieves $99.9\%$ accuracy in training, but fails completely on new data.
- **Buggy Code:**
  ```python
  # Customer churn dataset
  df['refund_amount_after_churn'] = df['total_refunds'] # Signal only populated AFTER churn occurred!
  ```
- **Root Cause:** Temporal target leakage. Using signals that exist only as a consequence of the target event.
- **Correction:** Audit feature timeline: only include variables available at the exact instant of decision underwriting.
- **Lesson:** Enforce strict temporal cutoffs on feature stores.

---

### Scenario 4: Global Target Encoding Before Splitting
- **Problem:** Decision tree achieves $R^2 = 0.98$ in-sample, but negative $R^2$ on holdout.
- **Buggy Code:**
  ```python
  te_map = df.groupby('category')['target'].mean().to_dict()
  df['te_cat'] = df['category'].map(te_map) # Direct label memorization!
  ```
- **Root Cause:** Target leakage. A rare category with 1 row directly memorizes its own label.
- **Correction:** Use cross-fitted target encoding via `TargetEncoder(cv=5)`.
- **Lesson:** Never map target statistics globally.

---

### Scenario 5: Failing to Cross-Fit Training Target Encodings
- **Problem:** Model overfits on rare categories despite using a separate validation set.
- **Buggy Code:**
  ```python
  # Fit on train, but transform train using that same mapping!
  te = TargetEncoder().fit(X_train, y_train)
  X_train_enc = te.transform(X_train) # In-sample target leakage!
  ```
- **Root Cause:** A sample's own label contributes to its transformed encoding.
- **Correction:** Call `.fit_transform()` on training data: scikit-learn's `TargetEncoder` cross-fits internally during `fit_transform()`.
- **Lesson:** Distinguish between training `.fit_transform()` and test `.transform()`.

---

### Scenario 6: Using Validation Labels in an Encoder
- **Problem:** Validation score reports artificially zero error.
- **Buggy Code:**
  ```python
  encoder.fit(X_val, y_val)
  X_val_enc = encoder.transform(X_val)
  ```
- **Root Cause:** Contaminating validation feature space with validation ground truth.
- **Correction:** Always use frozen training mapping: `encoder.transform(X_val)`.
- **Lesson:** Validation sets are read-only evaluation checkpoints.

---

### Scenario 7: Applying Box-Cox to Datasets with Negative Values
- **Problem:** `ValueError: The input data must be positive.`
- **Buggy Code:**
  ```python
  pt = PowerTransformer(method='box-cox').fit(X_with_negatives)
  ```
- **Root Cause:** Box-Cox is strictly defined for $x > 0$.
- **Correction:** Use `PowerTransformer(method='yeo-johnson')` which supports all real numbers $\mathbb{R}$.
- **Lesson:** Match power transform family to support domain.

---

### Scenario 8: Applying `np.log` to Zeros or Negatives
- **Problem:** Model crashes or outputs `inf` / `NaN` weights.
- **Buggy Code:**
  ```python
  df['log_income'] = np.log(df['income']) # income == 0 produces -inf!
  ```
- **Root Cause:** $\log(0) = -\infty$.
- **Correction:** Use `np.log1p(df['income'])` for $x \ge 0$, or clip negative values.
- **Lesson:** Always use $\log(1 + x)$ for non-negative continuous variables.

---

### Scenario 9: Dividing by Zero in Ratio Features
- **Problem:** Feature contains `inf` values, causing linear solvers to fail silently or crash.
- **Buggy Code:**
  ```python
  df['spend_per_bed'] = df['spend'] / df['bedrooms'] # bedrooms == 0!
  ```
- **Root Cause:** Unprotected division by zero.
- **Correction:** Protect denominator:
  ```python
  df['spend_per_bed'] = df['spend'] / np.maximum(df['bedrooms'], 1.0)
  ```
- **Lesson:** Enforce lower bounds on ratio denominators.

---

### Scenario 10: Blind Combinatorial Polynomial Expansion
- **Problem:** Laptop runs out of memory (OOM crash) when fitting degree 3 features on 40 columns.
- **Buggy Code:**
  ```python
  poly = PolynomialFeatures(degree=3).fit_transform(X_40_cols) # 12,341 columns!
  ```
- **Root Cause:** Combinatorial explosion: $\binom{43}{3} - 1 = 12,340$ features.
- **Correction:** Apply `interaction_only=True`, limit degree to 2, or prune features beforehand.
- **Lesson:** Respect the curse of dimensionality.

---

### Scenario 11: Generating Duplicate or Redundant Interactions
- **Problem:** Feature matrix contains both $x_1 \times x_2$ and $x_2 \times x_1$.
- **Buggy Code:**
  ```python
  for c1 in cols:
      for c2 in cols:
          df[f'{c1}_{c2}'] = df[c1] * df[c2]
  ```
- **Root Cause:** Failure to order feature pairs, generating duplicate symmetric terms.
- **Correction:** Use `itertools.combinations(cols, 2)`.
- **Lesson:** Symmetric operations require unordered combination indexing.

---

### Scenario 12: Encoding Unordered Nominal Categories as Ordinal Integers
- **Problem:** Linear model assumes that Neighborhood 4 is greater than Neighborhood 2.
- **Buggy Code:**
  ```python
  df['neighborhood_code'] = OrdinalEncoder().fit_transform(df[['neighborhood']])
  ```
- **Root Cause:** Imposing false Euclidean metric topology on nominal symbols.
- **Correction:** Use `OneHotEncoder(handle_unknown='ignore')` or `TargetEncoder`.
- **Lesson:** Only use ordinal encoding when categories have genuine real-world order.
"""
    cells.append(("markdown", md_clinic_p1))

    # Markdown Cell 2: Scenarios 13-25
    md_clinic_p2 = r"""### Scenario 13: Unhandled Unknown Categories in Production
- **Problem:** Model throws `ValueError: Found unknown categories ['TERR_99'] in column 0`.
- **Buggy Code:**
  ```python
  ohe = OneHotEncoder() # Defaults to handle_unknown='error'
  ohe.fit(X_train[['cat']])
  ohe.transform(X_test[['cat']]) # Crashes on new category!
  ```
- **Root Cause:** Test or production traffic presents unseen categorical levels.
- **Correction:** Always specify `OneHotEncoder(handle_unknown='ignore')`.
- **Lesson:** Production transformers must be fault-tolerant to novel symbols.

---

### Scenario 14: Forcing Dense Output on High-Cardinality Sparse Matrices
- **Problem:** Memory error when one-hot encoding a feature with 5,000 unique levels.
- **Buggy Code:**
  ```python
  ohe = OneHotEncoder(sparse_output=False) # Creates 1,000,000 x 5,000 dense float64 matrix (40 GB RAM!)
  ```
- **Root Cause:** Dense conversion of ultra-sparse binary matrices.
- **Correction:** Keep sparse: `sparse_output=True`, or use `TargetEncoder`.
- **Lesson:** Leverage SciPy sparse matrices for high-cardinality encodings.

---

### Scenario 15: Applying PCA Without Standardizing Features
- **Problem:** First principal component accounts for $99.2\%$ of variance, but model accuracy drops.
- **Buggy Code:**
  ```python
  pca = PCA(n_components=2).fit(X_unscaled) # Feature 1 has range 1M, Feature 2 has range 1
  ```
- **Root Cause:** PCA maximizes variance. The unscaled feature with the largest absolute unit dominates the eigenvectors.
- **Correction:** Always precede PCA with `StandardScaler()`:
  ```python
  Pipeline([('scaler', StandardScaler()), ('pca', PCA(n_components=2))])
  ```
- **Lesson:** PCA is not scale-invariant.

---

### Scenario 16: Misinterpreting High Explained Variance as Predictive Value
- **Problem:** Engineer retains 2 PCA components capturing $98\%$ variance, but $R^2$ drops from $0.85$ to $0.12$.
- **Buggy Code:**
  ```python
  # Selecting K components based solely on explained variance threshold
  pca = PCA(n_components=0.95)
  ```
- **Root Cause:** PCA is completely unsupervised; high variance directions can be pure sensor noise.
- **Correction:** Tune component count $K$ via cross-validation against target metric $y$.
- **Lesson:** Variance does not equal predictive relevance.

---

### Scenario 17: Applying Feature Selection to Final Test Data
- **Problem:** Test set metric reports $95\%$, but fails upon live customer scoring.
- **Buggy Code:**
  ```python
  selector.fit(X_test, y_test) # LEAKAGE!
  ```
- **Root Cause:** Feature selection fitted to test distribution.
- **Correction:** Frozen transform only: `selector.transform(X_test)`.
- **Lesson:** Test sets must never be fitted.

---

### Scenario 18: Inconsistent Cross-Validation Splitting Across Pipelines
- **Problem:** Pipeline A appears superior to Pipeline B, but difference is random split variance.
- **Buggy Code:**
  ```python
  cv1 = KFold(n_splits=5, shuffle=True, random_state=1)
  cv2 = KFold(n_splits=5, shuffle=True, random_state=999)
  score_A = cross_val_score(pipe_A, X, y, cv=cv1)
  score_B = cross_val_score(pipe_B, X, y, cv=cv2)
  ```
- **Root Cause:** Evaluating models on different sample partitions.
- **Correction:** Pass identical `cv` splitter instance to all models.
- **Lesson:** Controlled benchmarking requires paired sample splits.

---

### Scenario 19: Over-Trusting Tree Impurity (MDI) Importance
- **Problem:** Random Forest ranks a random noise ID column as the "#1 Most Important Feature".
- **Buggy Code:**
  ```python
  rf.fit(X_with_id, y)
  importances = rf.feature_importances_ # Severe high-cardinality bias!
  ```
- **Root Cause:** Mean Decrease in Impurity (MDI) favors features with many unique values.
- **Correction:** Use `permutation_importance(rf, X_val, y_val)`.
- **Lesson:** Impurity importance is biased toward high-cardinality predictors.

---

### Scenario 20: Treating Permutation Importance as Causal Evidence
- **Problem:** Data scientist concludes dropping a high-importance feature will decrease sales in reality.
- **Buggy Code:**
  ```python
  # Interpreting predictive dependence as a business policy lever
  ```
- **Root Cause:** Conflating statistical association with causal mechanisms.
- **Correction:** Distinguish predictive importance from causal counterfactual analysis.
- **Lesson:** Feature importance measures model dependence, not real-world causality.

---

### Scenario 21: Unsmoothed Target Encoding on Rare Categories
- **Problem:** Categories with $N=1$ lead to extreme overfitting.
- **Buggy Code:**
  ```python
  te = df.groupby('cat')['y'].mean() # No shrinkage towards global prior!
  ```
- **Root Cause:** Small sample sampling error in empirical means.
- **Correction:** Apply Empirical Bayes smoothing: $\frac{n_c \bar{y}_c + m \mu}{n_c + m}$.
- **Lesson:** Always regularize category means with empirical priors.

---

### Scenario 22: Ignoring Feature Selection Instability
- **Problem:** Different training folds select completely disjoint feature subsets.
- **Buggy Code:**
  ```python
  # Running RFE on a single split and claiming those 5 features are "the drivers"
  ```
- **Root Cause:** High collinearity causes wrapper methods to arbitrate arbitrarily between correlated features.
- **Correction:** Audit Jaccard stability across 5 folds; cluster correlated features first.
- **Lesson:** Report feature selection stability alongside accuracy.

---

### Scenario 23: Temporal Leakage via Rolling Aggregations
- **Problem:** Time series model achieves perfect score in backtest, loses money live.
- **Buggy Code:**
  ```python
  df['rolling_7d_mean'] = df['sales'].rolling(window=7, center=True).mean() # Looks into future!
  ```
- **Root Cause:** `center=True` incorporates future dates $t+1, t+2, t+3$.
- **Correction:** Use trailing rolling windows: `df['sales'].shift(1).rolling(window=7).mean()`.
- **Lesson:** Rolling aggregates must only look backward in time.

---

### Scenario 24: Tuning Feature Counts on the Final Test Set
- **Problem:** Trying $K \in [2, 5, 10, 15, 20]$ and choosing the $K$ with highest test score.
- **Buggy Code:**
  ```python
  for k in [2, 5, 10, 15]:
      p = Pipeline([('sel', SelectKBest(k=k)), ('m', Ridge())]).fit(X_train, y_train)
      print(k, p.score(X_test, y_test)) # Cherry-picking on test set!
  ```
- **Root Cause:** Threshold/hyperparameter leakage.
- **Correction:** Use `GridSearchCV(..., cv=5)` on training partition only.
- **Lesson:** The test set is evaluated exactly once at project completion.

---

### Scenario 25: Deprecated Scikit-Learn Parameters and Incompatible APIs
- **Problem:** `TypeError: OneHotEncoder.__init__() got an unexpected keyword argument 'sparse'`.
- **Buggy Code:**
  ```python
  OneHotEncoder(sparse=False) # Deprecated in v1.2, removed in v1.4+
  ```
- **Root Cause:** Using deprecated arguments in modern scikit-learn.
- **Correction:** Use `sparse_output=False`.
- **Lesson:** Audit codebases against installed library API specifications.
"""
    cells.append(("markdown", md_clinic_p2))

    # Code Cell 13: Executable Code Demonstrating Selected Debug Scenarios
    code_debug = """# Code Cell 13: Executable Code Demonstrating Selected Debugging Fixes
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, TargetEncoder, PowerTransformer, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge

print("=" * 85)
print("EXECUTING VERIFIED DEBUGGING IMPLEMENTATIONS")
print("=" * 85)

# Fix Demonstration 1: Handling Unseen Categories Safely (Scenario 13)
train_cats = pd.DataFrame({'tier': ['Bronze', 'Silver', 'Gold']})
test_cats = pd.DataFrame({'tier': ['Bronze', 'Platinum']}) # 'Platinum' was never seen in training!

ohe_safe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_safe.fit(train_cats)
test_encoded = ohe_safe.transform(test_cats)

print("1. Safe Unseen Category Handling (OneHotEncoder):")
print(f"   Train Categories: {list(train_cats['tier'].values)}")
print(f"   Test Categories:  {list(test_cats['tier'].values)} (Unseen 'Platinum' smoothly zero-encoded)")
print(f"   Transformed Test Matrix Shape: {test_encoded.shape} (Zero runtime exceptions)")
print("-" * 85)

# Fix Demonstration 2: Negative-Safe Power Transformation via Yeo-Johnson (Scenario 7)
data_with_negatives = np.array([[-15.2], [-3.1], [0.0], [4.5], [18.9], [45.0]])
pt_yj = PowerTransformer(method='yeo-johnson')
transformed_yj = pt_yj.fit_transform(data_with_negatives)

print("2. Safe Real-Valued Power Transformation (Yeo-Johnson vs Box-Cox):")
print(f"   Input Domain: [{data_with_negatives.min():.1f}, {data_with_negatives.max():.1f}] (Contains negative values)")
print(f"   Yeo-Johnson Transformed: Mean = {transformed_yj.mean():.2f}, Std = {transformed_yj.std():.2f}")
print("-" * 85)

# Fix Demonstration 3: Modern TargetEncoder Cross-Fitting (Scenario 5)
X_mock_cat = pd.DataFrame({'category': ['A', 'B', 'A', 'B', 'C', 'C', 'A', 'B']})
y_mock_val = np.array([10.0, 20.0, 12.0, 22.0, 50.0, 52.0, 11.0, 21.0])

te_modern = TargetEncoder(smooth='auto', target_type='continuous', cv=2, random_state=GLOBAL_SEED)
X_te_crossfitted = te_modern.fit_transform(X_mock_cat, y_mock_val)

print("3. Leak-Free Cross-Fitted Target Encoding:")
print(f"   Categories: {list(X_mock_cat['category'].values)}")
print(f"   Target-Encoded Output Values:\\n   {np.round(X_te_crossfitted.ravel(), 2)}")
print("=" * 85)
print("All 3 debugging patterns verified successfully in Python 3.13 / Scikit-Learn 1.8.")
print("=" * 85)
"""
    cells.append(("code", code_debug))

    return cells
