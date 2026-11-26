"""part13_debugging_clinic.py
Week 10 Day 70 - Part 13: Section 16 Real-World Debugging Clinic (20 Production Failure Cases)
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 16 Overview
    md_sec16 = """# Section 16 — Real-World Debugging Clinic: Twenty Production Failure Cases

This clinic dissects 20 realistic, high-impact bugs, statistical pitfalls, and configuration mistakes encountered when engineering gradient boosting pipelines with LightGBM, CatBoost, and Scikit-Learn.

---

### Clinic Format
For every scenario:
1. **Problem Description**
2. **Incorrect / Problematic Code**
3. **Root Cause Analysis**
4. **Corrected Code / Workflow**
5. **Expected Behavior**
6. **Key Engineering Takeaway**
"""
    cells.append(("markdown", md_sec16))

    # Markdown Cell 2: Scenarios 1 to 10
    md_scenarios_1_10 = """### Scenario 1: Arbitrary LabelEncoder on Nominal Categorical Columns
- **Problem:** A data scientist uses `LabelEncoder` to convert `Payment_Type` (`["Cash", "Credit", "Crypto"]`) into integers for GBDT.
- **Problematic Code:**
  ```python
  from sklearn.preprocessing import LabelEncoder
  df['Payment_Type'] = LabelEncoder().fit_transform(df['Payment_Type'])
  ```
- **Root Cause:** `LabelEncoder` is strictly designed for 1D target labels $y$, not feature columns $X$. Mapping nominal categories to integers forces trees to evaluate splits like $X_j \\le 1.5$, creating false metric ordering.
- **Corrected Code:**
  ```python
  from sklearn.preprocessing import OneHotEncoder
  # Or use OrdinalEncoder with categorical_features in HistGBR / LightGBM
  ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  ```
- **Expected Behavior:** Unbiased, order-free feature representation.
- **Lesson:** Never use `LabelEncoder` on input feature matrices.

---

### Scenario 2: OneHotEncoder Crashing on Novel Production Categories
- **Problem:** A deployed pipeline crashes with `ValueError: Found unknown categories ['Express'] in col 0 during transform`.
- **Problematic Code:**
  ```python
  ohe = OneHotEncoder() # Default handle_unknown='error'
  ohe.fit(X_train[['shipping_tier']])
  ```
- **Root Cause:** By default, scikit-learn's `OneHotEncoder` raises an exception when encountering an unseen category at test time.
- **Corrected Code:**
  ```python
  ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
  ```
- **Expected Behavior:** Unknown categories are represented as an all-zero indicator row, allowing inference to proceed smoothly.
- **Lesson:** Always configure `handle_unknown='ignore'` in production serving pipelines.

---

### Scenario 3: Catastrophic Target Leakage via Naive In-Sample Target Encoding
- **Problem:** A credit scoring model achieves 99.8% training ROC-AUC but collapses to 52.1% on the production validation set.
- **Problematic Code:**
  ```python
  means = df.groupby('merchant_id')['fraud_label'].mean()
  df['merchant_encoded'] = df['merchant_id'].map(means)
  ```
- **Root Cause:** Each observation's target label is incorporated into its own feature value, creating artificial target memorization.
- **Corrected Code:**
  ```python
  from sklearn.preprocessing import TargetEncoder
  te = TargetEncoder(smooth='auto', cv=5)
  X_train_encoded = te.fit_transform(X_train[['merchant_id']], y_train)
  X_test_encoded = te.transform(X_test[['merchant_id']])
  ```
- **Expected Behavior:** Out-of-fold cross-fitting eliminates in-sample label leakage.
- **Lesson:** Never compute target encoding naively across the entire dataset.

---

### Scenario 4: Preprocessing Data Before Calling `train_test_split`
- **Problem:** Data imputers and scalers are fitted on the entire DataFrame prior to splitting.
- **Problematic Code:**
  ```python
  df_imputed = SimpleImputer(strategy='median').fit_transform(df)
  X_train, X_test, y_train, y_test = train_test_split(df_imputed, y)
  ```
- **Root Cause:** The global median computes statistics using test fold data, leaking test distribution information into training.
- **Corrected Code:**
  ```python
  X_train, X_test, y_train, y_test = train_test_split(df, y)
  imputer = SimpleImputer(strategy='median')
  X_train_imp = imputer.fit_transform(X_train)
  X_test_imp = imputer.transform(X_test)
  ```
- **Expected Behavior:** Transformers learn parameters exclusively from training data.
- **Lesson:** Always partition data before fitting any data transformer.

---

### Scenario 5: Imputing Categorical Columns with Arbitrary Numeric Values
- **Problem:** Categorical string columns with missing entries are imputed with `-999`.
- **Problematic Code:**
  ```python
  df['city'] = df['city'].fillna(-999)
  ```
- **Root Cause:** Mixing integer placeholders into string categories corrupts string type parsing in LightGBM and CatBoost.
- **Corrected Code:**
  ```python
  df['city'] = df['city'].fillna('missing')
  # Or use native missing handling in HistGBR / CatBoost
  ```
- **Expected Behavior:** Missingness is preserved as an explicit discrete category.
- **Lesson:** Treat categorical missingness with explicit category labels or native algorithms.

---

### Scenario 6: Discarding Informative Missingness in Simple Imputation
- **Problem:** Sensor telemetry with informative missingness loses predictive power after median imputation.
- **Problematic Code:**
  ```python
  imputer = SimpleImputer(strategy='median')
  ```
- **Root Cause:** Imputing values without an indicator obscures whether a reading was originally missing.
- **Corrected Code:**
  ```python
  imputer = SimpleImputer(strategy='median', add_indicator=True)
  ```
- **Expected Behavior:** Appends binary columns indicating original missing entries.
- **Lesson:** When missingness itself carries predictive information, enable missing indicators.

---

### Scenario 7: Misconfigured LightGBM Categorical Feature Passing
- **Problem:** LightGBM treats integer-coded categorical columns as ordinary numeric variables, building suboptimal splits.
- **Problematic Code:**
  ```python
  lgb_model.fit(X_train, y_train) # Categoricals were encoded as integers 0, 1, 2
  ```
- **Root Cause:** Without specifying categorical columns, LightGBM defaults to continuous numerical histogram binning.
- **Corrected Code:**
  ```python
  # Cast columns to pandas 'category' dtype
  for col in cat_cols:
      X_train[col] = X_train[col].astype('category')
  lgb_model.fit(X_train, y_train)
  ```
- **Expected Behavior:** LightGBM automatically applies Fisher-exact optimal categorical subset partitioning.
- **Lesson:** Use pandas `category` dtypes or explicit `categorical_feature` arguments in LightGBM.

---

### Scenario 8: CatBoost Crashing on Numeric $NaN$ in Categorical Columns
- **Problem:** CatBoost raises `CatBoostError: Invalid type for cat_feature: float`.
- **Problematic Code:**
  ```python
  # df['region'] contains np.nan (which is float type in pandas)
  cb_model.fit(X, y, cat_features=['region'])
  ```
- **Root Cause:** In pandas, `np.nan` converts string object columns into mixed types, which CatBoost rejects.
- **Corrected Code:**
  ```python
  X['region'] = X['region'].astype(str).fillna('missing')
  cb_model.fit(X, y, cat_features=['region'])
  ```
- **Expected Behavior:** Pure string types pass seamlessly into CatBoost's categorical processor.
- **Lesson:** Sanitize categorical columns to pure string representations before feeding into CatBoost.

---

### Scenario 9: LightGBM `num_leaves` Exceeding $2^{\\text{max\\_depth}}$
- **Problem:** A practitioner sets `max_depth=5` and `num_leaves=128`, expecting higher model capacity.
- **Problematic Code:**
  ```python
  lgb.LGBMRegressor(max_depth=5, num_leaves=128)
  ```
- **Root Cause:** A binary tree with depth 5 can have at most $2^5 = 32$ leaves. Setting `num_leaves=128` is redundant and misleading.
- **Corrected Code:**
  ```python
  lgb.LGBMRegressor(max_depth=5, num_leaves=25) # num_leaves strictly < 2^max_depth
  ```
- **Expected Behavior:** Well-regularized leaf-wise tree structure.
- **Lesson:** Always obey the rule: $\\text{num\\_leaves} < 2^{\\text{max\\_depth}}$.

---

### Scenario 10: Unconstrained Leaf-Wise Growth on Small Datasets ($N < 1,000$)
- **Problem:** LightGBM with default `num_leaves=31` memorizes training noise on an $N=400$ medical dataset.
- **Problematic Code:**
  ```python
  lgb.LGBMClassifier(num_leaves=31, min_child_samples=20).fit(X_small, y_small)
  ```
- **Root Cause:** On small datasets, 31 leaves allows trees to isolate tiny clusters of 2–3 samples per leaf.
- **Corrected Code:**
  ```python
  lgb.LGBMClassifier(num_leaves=7, max_depth=3, min_child_samples=30)
  ```
- **Expected Behavior:** Constrains tree capacity to prevent small-sample memorization.
- **Lesson:** For small datasets, restrict `num_leaves` to 7–15 and increase `min_child_samples`.
"""
    cells.append(("markdown", md_scenarios_1_10))

    # Markdown Cell 3: Scenarios 11 to 20
    md_scenarios_11_20 = """### Scenario 11: CatBoost `depth` Set Too High Leading to Memory Exhaustion
- **Problem:** A modeler configures `cb.CatBoostRegressor(depth=12)` and experiences an Out-Of-Memory (OOM) crash.
- **Problematic Code:**
  ```python
  cb.CatBoostRegressor(depth=12)
  ```
- **Root Cause:** CatBoost builds symmetric oblivious trees. A depth of 12 constructs exactly $2^{12} = 4,096$ leaves per tree. Across 1,000 iterations, the model requires massive RAM.
- **Corrected Code:**
  ```python
  cb.CatBoostRegressor(depth=6) # 2^6 = 64 leaves (standard recommended depth)
  ```
- **Expected Behavior:** Fast, memory-efficient tree construction.
- **Lesson:** In CatBoost, standard tree depths are 4 to 8. Depths above 10 are rarely justified.

---

### Scenario 12: High Learning Rate Causing Divergence in Gradient Boosting
- **Problem:** Training loss fluctuates wildly and explodes to infinity or $NaN$.
- **Problematic Code:**
  ```python
  HistGradientBoostingRegressor(learning_rate=0.8, max_iter=500)
  ```
- **Root Cause:** A learning rate of 0.8 takes excessively large steps along the negative gradient, overshooting the local minimum.
- **Corrected Code:**
  ```python
  HistGradientBoostingRegressor(learning_rate=0.05, max_iter=500, early_stopping=True)
  ```
- **Expected Behavior:** Smooth, monotonic loss reduction with automated early stopping.
- **Lesson:** Keep learning rates between 0.01 and 0.1 for stable convergence.

---

### Scenario 13: Using Early Stopping Without an Independent Validation Split
- **Problem:** `early_stopping_rounds` is enabled, but the model halts on training loss rather than validation loss.
- **Problematic Code:**
  ```python
  lgb_model.fit(X_train, y_train, eval_set=[(X_train, y_train)])
  ```
- **Root Cause:** Evaluating early stopping on the training set never triggers stopping because training loss continues decreasing indefinitely.
- **Corrected Code:**
  ```python
  lgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50)])
  ```
- **Expected Behavior:** Halts training when validation loss fails to improve for 50 consecutive rounds.
- **Lesson:** Early stopping requires a completely separate validation holdout.

---

### Scenario 14: Optimizing Classification Decision Thresholds on the Test Set
- **Problem:** A practitioner evaluates probability thresholds on the final test set to maximize reported test $F_1$.
- **Problematic Code:**
  ```python
  test_probs = model.predict_proba(X_test)[:, 1]
  best_tau = max(thresholds, key=lambda t: f1_score(y_test, (test_probs >= t)))
  ```
- **Root Cause:** Tuning decision thresholds on test data is blatant **test set leakage**, producing over-optimistic performance claims.
- **Corrected Code:**
  ```python
  # Tune threshold strictly on validation set
  val_probs = model.predict_proba(X_val)[:, 1]
  best_tau = max(thresholds, key=lambda t: f1_score(y_val, (val_probs >= t)))
  # Apply best_tau once to test set
  test_preds = (test_probs >= best_tau).astype(int)
  ```
- **Expected Behavior:** Unbiased, honest evaluation of production threshold performance.
- **Lesson:** Never tune any parameter or decision boundary on the test set.

---

### Scenario 15: Excessive Regularization Causing Severe Model Underfitting
- **Problem:** A GBDT model achieves an $R^2$ of only 0.12 on both training and validation sets.
- **Problematic Code:**
  ```python
  HistGradientBoostingRegressor(l2_regularization=10000.0, min_samples_leaf=500)
  ```
- **Root Cause:** Massive L2 regularization forces optimal leaf weights $w_j^* = -G_j / (H_j + \\lambda)$ to shrink toward zero.
- **Corrected Code:**
  ```python
  HistGradientBoostingRegressor(l2_regularization=1.0, min_samples_leaf=20)
  ```
- **Expected Behavior:** Balanced leaf shrinkage preventing overfitting without crippling model capacity.
- **Lesson:** Start with baseline regularization ($\lambda = 1.0$) and increase gradually only if validation curves diverge.

---

### Scenario 16: Optimizing Accuracy on Severely Imbalanced Datasets
- **Problem:** A fraud detection model reports 99.2% accuracy, yet catches 0 fraudulent transactions.
- **Problematic Code:**
  ```python
  # Dataset has 0.8% fraud prevalence
  model = HistGradientBoostingClassifier(scoring='accuracy')
  ```
- **Root Cause:** Predicting the majority class for every sample achieves 99.2% accuracy while recall is exactly 0.0.
- **Corrected Code:**
  ```python
  model = HistGradientBoostingClassifier(class_weight='balanced')
  # Evaluate using Precision-Recall AUC, F1, or Brier score
  ```
- **Expected Behavior:** Balances gradient weights to penalize false negatives heavily.
- **Lesson:** Never rely on accuracy for imbalanced classification tasks.

---

### Scenario 17: Evaluating Permutation Importance on Training Data (MDI Fallacy)
- **Problem:** Permutation importance is run on `X_train`, falsely identifying random ID noise as the top predictor.
- **Problematic Code:**
  ```python
  perm = permutation_importance(model, X_train, y_train)
  ```
- **Root Cause:** An overfitted tree relies heavily on memorized noise in the training set; shuffling noise on training data harms training loss!
- **Corrected Code:**
  ```python
  perm = permutation_importance(model, X_val, y_val)
  ```
- **Expected Behavior:** Shuffling noise features on unseen data causes zero or negative drop in validation metrics.
- **Lesson:** Always compute permutation feature importance on held-out validation or test sets.

---

### Scenario 18: Misinterpreting Permutation Importance on Collinear Features
- **Problem:** Two identical sensor columns ($S_1 \\approx S_2$) both show near-zero permutation importance.
- **Problematic Code:**
  ```python
  # Practitioner concludes S1 and S2 are completely useless and drops both!
  ```
- **Root Cause:** When $S_1$ is permuted, the tree routes through $S_2$ to recover the signal. Permuting one collinear feature does not degrade the score.
- **Corrected Code:**
  ```python
  # Compute feature correlations; group collinear features or drop one before testing
  corr_matrix = X_train.corr()
  ```
- **Expected Behavior:** Correct identification of true predictive signal without collinearity masking.
- **Lesson:** Collinear features mask each other's permutation importance.

---

### Scenario 19: Inconsistent Preprocessing State Across Cross-Validation Folds
- **Problem:** Cross-validation scores are unstable because preprocessing transformations leak across fold boundaries.
- **Problematic Code:**
  ```python
  X_scaled = scaler.fit_transform(X) # Scaled globally before KFold loop
  ```
- **Root Cause:** Preprocessing transformations must be encapsulated inside a `Pipeline` so they are re-fitted independently on each fold.
- **Corrected Code:**
  ```python
  cv_pipeline = Pipeline([('scaler', StandardScaler()), ('model', model)])
  cross_val_score(cv_pipeline, X, y, cv=5)
  ```
- **Expected Behavior:** Leakage-safe, strictly independent fold evaluations.
- **Lesson:** Always encapsulate preprocessing and estimators inside a unified `Pipeline`.

---

### Scenario 20: Index Mismatch During Array and DataFrame Manipulations
- **Problem:** Merging encoded arrays back into pandas DataFrames causes index desynchronization and scrambled labels.
- **Problematic Code:**
  ```python
  X_encoded = pd.DataFrame(encoded_array) # Default integer index [0, 1, 2...]
  # Merged with original df that has non-contiguous index [14, 28, 92...]
  ```
- **Root Cause:** Index mismatch causes pandas to insert `NaN` values or misalign rows with target labels.
- **Corrected Code:**
  ```python
  X_encoded = pd.DataFrame(encoded_array, index=original_df.index, columns=feature_names)
  ```
- **Expected Behavior:** Perfect index alignment across transformations.
- **Lesson:** Always preserve DataFrame indices during custom transformation steps.
"""
    cells.append(("markdown", md_scenarios_1_10))
    cells.append(("markdown", md_scenarios_11_20))

    # Code Cell 17: Interactive Verification of Selected Fixes
    code_clinic_verify = """# Code Cell 17: Interactive Verification of Selected Debugging Clinic Fixes
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import root_mean_squared_error

print("=" * 85)
print("DEBUGGING CLINIC: INTERACTIVE VERIFICATION OF CRITICAL FIXES")
print("=" * 85)

# Verification of Scenario 2 Fix: OneHotEncoder with handle_unknown='ignore'
train_cats = pd.DataFrame({'tier': ['Bronze', 'Silver', 'Gold', 'Bronze']})
test_cats = pd.DataFrame({'tier': ['Silver', 'Platinum', 'Gold', 'Diamond']}) # Novel categories!

ohe_safe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_safe.fit(train_cats)
encoded_test = ohe_safe.transform(test_cats)

print("Verification of Scenario 2 (handle_unknown='ignore'):")
print(f"  Training Categories Known: {list(ohe_safe.categories_[0])}")
print(f"  Test Categories Encountered: {list(test_cats['tier'].values)}")
print("  Encoded Test Rows (Novel categories receive all-zero vectors without crashing):")
print(encoded_test)
assert encoded_test.shape == (4, 3), "Scenario 2 verification failed!"
print("  [SUCCESS] Pipeline handled novel categories gracefully without raising ValueError.")
print("-" * 85)

# Verification of Scenario 9 Fix: num_leaves < 2^max_depth Rule Check
max_d = 5
theoretical_max = 2 ** max_d
safe_leaves = 25
assert safe_leaves < theoretical_max, "Scenario 9 rule violation!"
print(f"Verification of Scenario 9 (Leaf-to-Depth Constraint):")
print(f"  max_depth = {max_d} -> Theoretical Max Leaves = {theoretical_max}")
print(f"  Configured num_leaves = {safe_leaves} strictly satisfies num_leaves < 2^max_depth!")
print("  [SUCCESS] Constrained tree complexity verified.")
print("=" * 85)
"""
    cells.append(("code", code_clinic_verify))

    return cells
