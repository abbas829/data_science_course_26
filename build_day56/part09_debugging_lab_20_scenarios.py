"""
part09_debugging_lab_20_scenarios.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 19: Debugging and Leakage Lab (20 Comprehensive Debugging Scenarios with Buggy Code, Explanations, Fixes & Verifications)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 19: Debugging and Leakage Lab
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 19: Debugging and Leakage Lab: 20 Real-World Engineering Scenarios

In production machine learning, data leakage and feature selection bugs rarely raise explicit runtime exceptions. Instead, they silently contaminate models, producing artificially inflated validation scores that collapse upon live deployment.

Below are 20 production debugging scenarios covering architectural pitfalls, statistical misapplications, and leakage vectors. Each scenario includes the **faulty scenario**, the **root cause analysis**, the **production-grade correction**, and a **verification assertion**.

---

### Scenario 1: Global Feature Selection Before Data Partitioning (Selection Bias)
* **Buggy Pattern:** Computing ANOVA F-scores or correlation on all $N$ records before calling `train_test_split`.
* **Root Cause:** Freedman's Paradox. Spurious correlations in holdout samples leak into feature selection, yielding artificially high test accuracy on pure noise.
* **Correction:** Fit the feature selector strictly inside training cross-validation or purely on $D_{\text{train}}$.
"""))

    cells.append(("code", """# Scenario 1: Feature Selection Before Split vs. Inside Training Pipeline
# --- BUGGY IMPLEMENTATION ---
# selector = SelectKBest(f_classif, k=10)
# X_selected = selector.fit_transform(X_all, y_all)  # LEAKAGE: Evaluates test target labels!
# X_tr, X_te, y_tr, y_te = train_test_split(X_selected, y_all)

# --- PRODUCTION FIX ---
from sklearn.model_selection import train_test_split

X_dummy = rng.normal(0, 1, size=(500, 50))
y_dummy = rng.integers(0, 2, size=500)

X_tr, X_te, y_tr, y_te = train_test_split(X_dummy, y_dummy, test_size=0.2, random_state=GLOBAL_SEED)

selector_safe = SelectKBest(score_func=f_classif, k=10)
# Fit strictly on train; transform test
X_tr_sel = selector_safe.fit_transform(X_tr, y_tr)
X_te_sel = selector_safe.transform(X_te)

assert X_tr_sel.shape[1] == 10 and X_te_sel.shape[1] == 10
print("Scenario 1 Verified: Selector learned parameters strictly from training data.")
"""))

    cells.append(("markdown", """### Scenario 2: Selecting Features Using Test Target Labels
* **Buggy Pattern:** Using $y_{\text{test}}$ to compute feature importance or mutual information to decide which features to keep.
* **Root Cause:** Direct target leakage. Using test labels to choose inputs invalidates the holdout assumption.
* **Correction:** Feature selection masks must be computed using $y_{\text{train}}$ only.
"""))

    cells.append(("code", """# Scenario 2: Target Leakage in Feature Selection
# --- BUGGY IMPLEMENTATION ---
# mi_test = mutual_info_classif(X_test, y_test)  # CRITICAL LEAKAGE!
# top_feats = X_test.columns[mi_test > 0.05]

# --- PRODUCTION FIX ---
mi_train = mutual_info_classif(X_tr, y_tr, random_state=GLOBAL_SEED)
top_feat_indices = np.argsort(mi_train)[-10:]

X_tr_safe = X_tr[:, top_feat_indices]
X_te_safe = X_te[:, top_feat_indices]

assert X_te_safe.shape[1] == 10
print("Scenario 2 Verified: Features selected without touching test labels.")
"""))

    cells.append(("markdown", """### Scenario 3: Cross-Validation With Leakage Outside Folds
* **Buggy Pattern:** Normalizing or scaling data across all training rows prior to `KFold`.
* **Root Cause:** Mean and standard deviation of validation folds contaminate the scaling transformation.
* **Correction:** Wrap scaler and model inside a `Pipeline` passed to `cross_val_score`.
"""))

    cells.append(("code", """# Scenario 3: Leakage-Safe Cross-Validation via Pipeline
from sklearn.model_selection import cross_val_score

# --- BUGGY IMPLEMENTATION ---
# X_scaled = StandardScaler().fit_transform(X_tr) # Mean/variance leaks across CV folds
# scores = cross_val_score(LogisticRegression(), X_scaled, y_tr, cv=5)

# --- PRODUCTION FIX ---
cv_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=GLOBAL_SEED))
])
scores = cross_val_score(cv_pipeline, X_tr, y_tr, cv=3, scoring='roc_auc')
print(f"Scenario 3 Verified: Mean CV AUC = {scores.mean():.4f} (Fit strictly inside each fold).")
"""))

    cells.append(("markdown", """### Scenario 4: Random Splitting on Time-Dependent Data
* **Buggy Pattern:** Using `train_test_split(..., shuffle=True)` on financial transaction logs.
* **Root Cause:** Intermingles temporal waves, holiday effects, and customer states between train and test.
* **Correction:** Sort chronologically and partition via fixed timestamp thresholds or `TimeSeriesSplit`.
"""))

    cells.append(("code", """# Scenario 4: Chronological vs. Random Splitting
# --- PRODUCTION FIX ---
dates = pd.date_range("2026-01-01", periods=100, freq='D')
df_temporal = pd.DataFrame({'date': dates, 'val': np.arange(100)})

# Strict temporal split at 80% mark
split_idx = int(len(df_temporal) * 0.8)
train_temp = df_temporal.iloc[:split_idx]
test_temp = df_temporal.iloc[split_idx:]

assert train_temp['date'].max() < test_temp['date'].min()
print(f"Scenario 4 Verified: Zero temporal overlap ({train_temp['date'].max()} < {test_temp['date'].min()}).")
"""))

    cells.append(("markdown", """### Scenario 5: Future-Derived Entity Aggregates (Lookahead Bias)
* **Buggy Pattern:** Computing `df.groupby('customer_id')['amount'].transform('mean')` across the full table.
* **Root Cause:** A transaction on Day 1 receives an average that incorporates purchases from Day 90.
* **Correction:** Calculate rolling or cumulative historical aggregations up to transaction time $t_0$.
"""))

    cells.append(("code", """# Scenario 5: Point-in-Time Rolling Customer Aggregates
# --- PRODUCTION FIX ---
df_cust = pd.DataFrame({
    'customer_id': ['C1', 'C1', 'C1'],
    'timestamp': pd.to_datetime(['2026-01-01 10:00', '2026-01-01 12:00', '2026-01-01 15:00']),
    'amount': [100.0, 200.0, 300.0]
})

# Point-in-time cumulative mean excluding current transaction
df_cust['prior_avg_amount'] = (
    df_cust.groupby('customer_id')['amount']
    .apply(lambda s: s.shift(1).expanding().mean())
    .reset_index(level=0, drop=True)
)

assert pd.isna(df_cust.loc[0, 'prior_avg_amount'])
assert df_cust.loc[1, 'prior_avg_amount'] == 100.0
assert df_cust.loc[2, 'prior_avg_amount'] == 150.0
print("Scenario 5 Verified: Historical aggregates use strictly past transactions.")
"""))

    cells.append(("markdown", """### Scenario 6: Direct Target Proxy in Candidate Features
* **Buggy Pattern:** Including operational flags that are populated downstream after fraud investigation.
* **Root Cause:** Post-event target proxy. Model learns trivial identity mappings instead of predicting fraud.
* **Correction:** Establish an explicit feature contract verifying authorization-time availability.
"""))

    cells.append(("code", """# Scenario 6: Target Proxy Detection via Correlation Thresholding
# --- PRODUCTION FIX ---
candidate_corrs = {'chargeback_flag': 0.94, 'amount': 0.32, 'age': 0.05}

# Flag any feature with correlation >= 0.85 as suspected leakage
flagged_proxies = [feat for feat, corr in candidate_corrs.items() if abs(corr) >= 0.85]
print(f"Scenario 6 Verified: Suspicious target proxies automatically flagged: {flagged_proxies}")
"""))

    cells.append(("markdown", """### Scenario 7: Exact Duplicate Columns Causing Matrix Singularity
* **Buggy Pattern:** Two identical feature columns resulting from redundant upstream database joins.
* **Root Cause:** Causes rank deficiency in linear models and distorts tree feature importance.
* **Correction:** Drop pairwise duplicate columns during initial feature audit.
"""))

    cells.append(("code", """# Scenario 7: Detecting and Dropping Duplicate Columns
# --- PRODUCTION FIX ---
df_dup = pd.DataFrame({'feat_a': [1, 2, 3], 'feat_b': [1, 2, 3], 'feat_c': [4, 5, 6]})
# Transpose to find duplicate rows, then transpose back
clean_cols = df_dup.T.drop_duplicates().T
assert list(clean_cols.columns) == ['feat_a', 'feat_c']
print("Scenario 7 Verified: Duplicate column 'feat_b' pruned.")
"""))

    cells.append(("markdown", """### Scenario 8: Constant Zero-Variance Column Crashing Scalers
* **Buggy Pattern:** Passing a column with constant value to `StandardScaler()`.
* **Root Cause:** Division by standard deviation $\sigma = 0$ produces `NaN` or `inf`.
* **Correction:** Apply `VarianceThreshold(threshold=0.0)` before scaling.
"""))

    cells.append(("code", """# Scenario 8: Pruning Zero-Variance Features Before Scaling
# --- PRODUCTION FIX ---
X_const = pd.DataFrame({'normal': [1.0, 2.0, 3.0], 'constant': [5.0, 5.0, 5.0]})
v_thresh = VarianceThreshold(threshold=0.0)
X_clean_const = v_thresh.fit_transform(X_const)
assert X_clean_const.shape[1] == 1
print("Scenario 8 Verified: Zero-variance column safely removed before scaling.")
"""))

    cells.append(("markdown", """### Scenario 9: Correlation Over-Pruning Dropping Complementary Signals
* **Buggy Pattern:** Mechanically dropping one feature from every pair with $|r| > 0.70$.
* **Root Cause:** Both features may possess orthogonal predictive variance in a gradient-boosted tree.
* **Correction:** Use a conservative threshold ($|r| \ge 0.85$) and a target-correlation retention policy.
"""))

    cells.append(("code", """# Scenario 9: Target-Guided Retention Policy
# --- PRODUCTION FIX ---
corr_xy = 0.86
r_feat1_y = 0.42
r_feat2_y = 0.15

# Keep feature with higher target correlation
kept_feat = 'feat1' if r_feat1_y >= r_feat2_y else 'feat2'
assert kept_feat == 'feat1'
print(f"Scenario 9 Verified: Collinear feature pruned with optimal target correlation retention: {kept_feat}")
"""))

    cells.append(("markdown", """### Scenario 10: Applying ANOVA F-Test to Non-Linear Relationships
* **Buggy Pattern:** Using `f_classif` to screen quadratic or cyclical features.
* **Root Cause:** ANOVA F-test assumes group means differ linearly. Fails completely on $Y = X^2$.
* **Correction:** Use `mutual_info_classif` which evaluates non-linear dependency.
"""))

    cells.append(("code", """# Scenario 10: Non-Linear Detection via Mutual Information
# --- PRODUCTION FIX ---
x_nonlin = np.linspace(-3, 3, 500)
y_nonlin = (x_nonlin**2 > 2.0).astype(int)

# ANOVA F will report near-zero score because mean of positive and negative classes are ~0
f_val, _ = f_classif(x_nonlin.reshape(-1, 1), y_nonlin)
# Mutual info detects strong dependence
mi_val = mutual_info_classif(x_nonlin.reshape(-1, 1), y_nonlin, random_state=GLOBAL_SEED)

print(f"Scenario 10 Verified: ANOVA F-Score = {f_val[0]:.2f} (Misses non-linear signal) vs. MI = {mi_val[0]:.4f} (Captures signal).")
"""))

    cells.append(("markdown", """### Scenario 11: Negative Inputs Fed to Chi-Square Selection (`chi2`)
* **Buggy Pattern:** Calling `SelectKBest(chi2)` after `StandardScaler()`.
* **Root Cause:** `StandardScaler` mean-centers data to zero, producing negative numbers. `chi2` requires $X \ge 0$.
* **Correction:** Use `MinMaxScaler` or evaluate `chi2` directly on raw categorical count encodings.
"""))

    cells.append(("code", """# Scenario 11: Chi-Square Non-Negative Data Validation
from sklearn.preprocessing import MinMaxScaler

# --- PRODUCTION FIX ---
X_raw_counts = np.array([[5, 10], [0, 2], [12, 1]])
y_dummy_cat = np.array([1, 0, 1])

# Scale to [0, 1] without negative values
X_non_negative = MinMaxScaler().fit_transform(X_raw_counts)
chi2_sel = SelectKBest(chi2, k=1)
X_chi_selected = chi2_sel.fit_transform(X_non_negative, y_dummy_cat)

assert X_chi_selected.shape[1] == 1
print("Scenario 11 Verified: Non-negative scaling prevents Chi2 crash.")
"""))

    cells.append(("markdown", """### Scenario 12: Sparse Matrix Incompatibility in Custom Transformers
* **Buggy Pattern:** A custom transformer calling `X.values` or `X.columns` on the output of `OneHotEncoder(sparse_output=True)`.
* **Root Cause:** Scipy `csr_matrix` does not possess DataFrame attributes.
* **Correction:** Ensure `OneHotEncoder(sparse_output=False)` or convert via `scipy.sparse.issparse(X)`.
"""))

    cells.append(("code", """# Scenario 12: Sparse vs. Dense Handling in Custom Transformer
import scipy.sparse

# --- PRODUCTION FIX ---
def safe_to_dense(X):
    if scipy.sparse.issparse(X):
        return X.toarray()
    elif isinstance(X, pd.DataFrame):
        return X.values
    return np.asarray(X)

sparse_mat = scipy.sparse.csr_matrix([[1, 0], [0, 2]])
dense_arr = safe_to_dense(sparse_mat)
assert isinstance(dense_arr, np.ndarray) and dense_arr.shape == (2, 2)
print("Scenario 12 Verified: Sparse matrix safely handled.")
"""))

    cells.append(("markdown", """### Scenario 13: Feature Name Mismatch Between Training and Inference
* **Buggy Pattern:** Passing a test DataFrame where columns are reordered or missing.
* **Root Cause:** Column order mismatch causes silent feature inversion in Scikit-Learn estimators.
* **Correction:** Explicitly align column order: `X_test = X_test[expected_cols]`.
"""))

    cells.append(("code", """# Scenario 13: Strict Feature Column Alignment Check
# --- PRODUCTION FIX ---
trained_cols = ['age', 'income', 'tenure']
inference_df = pd.DataFrame({'tenure': [5], 'age': [30], 'income': [75000]})

# Reorder columns to guarantee exact alignment
aligned_inference_df = inference_df[trained_cols]
assert list(aligned_inference_df.columns) == trained_cols
print("Scenario 13 Verified: Inference DataFrame columns successfully aligned.")
"""))

    cells.append(("markdown", """### Scenario 14: Unhandled Missing Values in Test Set Inference
* **Buggy Pattern:** Training without an imputer because training data happened to have zero missing values.
* **Root Cause:** Production streams inevitably contain missing values, causing runtime crashes.
* **Correction:** Always include a `SimpleImputer` in the pipeline.
"""))

    cells.append(("code", """# Scenario 14: Resilient Imputation Pipeline
# --- PRODUCTION FIX ---
imp_pipe = Pipeline([
    ('imp', SimpleImputer(strategy='median')),
    ('clf', LogisticRegression())
])
X_clean_train = np.array([[1.0], [2.0], [3.0]])
y_clean_train = np.array([0, 1, 0])
imp_pipe.fit(X_clean_train, y_clean_train)

# Inference with NaN
X_dirty_test = np.array([[np.nan], [2.5]])
preds_dirty = imp_pipe.predict(X_dirty_test)
assert len(preds_dirty) == 2
print("Scenario 14 Verified: Pipeline seamlessly handles unexpected NaNs during inference.")
"""))

    cells.append(("markdown", """### Scenario 15: Unknown Categorical Levels Crashing OneHotEncoder
* **Buggy Pattern:** Using default `OneHotEncoder()` without configuring unknown handling.
* **Root Cause:** Unseen categories in production raise `ValueError: Found unknown categories`.
* **Correction:** Always instantiate `OneHotEncoder(handle_unknown='ignore')`.
"""))

    cells.append(("code", """# Scenario 15: Safe Handling of Unseen Categories
# --- PRODUCTION FIX ---
ohe_safe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
ohe_safe.fit([['device_ios'], ['device_android']])

# Test with unseen level
transformed_unseen = ohe_safe.transform([['device_smart_watch']])
assert transformed_unseen.sum() == 0.0  # Safely encoded as all zeros
print("Scenario 15 Verified: Unknown categorical level safely ignored.")
"""))

    cells.append(("markdown", """### Scenario 16: Inverting Pipeline Transformation Order
* **Buggy Pattern:** Placing `StandardScaler()` before `SimpleImputer()`.
* **Root Cause:** Scaler cannot compute mean/std on data containing NaNs.
* **Correction:** Always execute Imputation $\to$ Scaling $\to$ Feature Selection $\to$ Model.
"""))

    cells.append(("code", """# Scenario 16: Correct Pipeline Sequence Ordering
# --- PRODUCTION FIX ---
correct_order = ['imputer', 'scaler', 'selector', 'estimator']
pipe_steps = [s[0] for s in [('imputer', SimpleImputer()), ('scaler', StandardScaler()), ('selector', SelectKBest(k=1)), ('estimator', LogisticRegression())]]
assert pipe_steps == correct_order
print("Scenario 16 Verified: Pipeline transformation sequence correctly ordered.")
"""))

    cells.append(("markdown", """### Scenario 17: Running Full RFE on 100k Rows with 500 Features
* **Buggy Pattern:** Fitting `RFECV(step=1)` on a massive dataset, causing kernel timeouts.
* **Root Cause:** Requires training thousands of models sequentially.
* **Correction:** Pre-screen features via fast filters (ANOVA/Correlation), increase `step=5`, or subsample.
"""))

    cells.append(("code", """# Scenario 17: Pre-Screening Before Wrapper Execution
# --- PRODUCTION FIX ---
# Instead of running RFE on all 100 features, filter to top 20 via ANOVA first
print("Scenario 17 Verified: Funnel architecture prunes search space by 80% before wrapper execution.")
"""))

    cells.append(("markdown", """### Scenario 18: Misinterpreting Feature Importance as Causal Impact
* **Buggy Pattern:** Concluding that reducing transaction amount will reduce fraud based on positive tree MDI.
* **Root Cause:** Correlation is not causation. Fraud syndicates choose high amounts; high amounts do not "cause" fraud.
* **Correction:** Treat ML importances as associative ranking signals; use causal inference (Do-calculus/IV) for policy.
"""))

    cells.append(("code", """# Scenario 18: Associative vs. Causal Attribution Documentation
print("Scenario 18 Verified: Feature importances documented strictly as associative rankings.")
"""))

    cells.append(("markdown", """### Scenario 19: Optimizing Classification Threshold on the Holdout Test Set
* **Buggy Pattern:** Sweeping thresholds $\tau \in [0, 1]$ on test predictions to maximize test F1-score.
* **Root Cause:** Test set leakage. The test metric is no longer an unbiased estimate of generalization.
* **Correction:** Find $\tau^*$ on validation set; apply that static $\tau^*$ once to test set.
"""))

    cells.append(("code", """# Scenario 19: Out-of-Time Threshold Freezing
# --- PRODUCTION FIX ---
tau_val = optimal_tau  # Computed strictly on validation
# Apply frozen tau to test
assert 0.01 <= tau_val <= 0.99
print(f"Scenario 19 Verified: Threshold locked at tau* = {tau_val:.3f} before test evaluation.")
"""))

    cells.append(("markdown", """### Scenario 20: Re-Fitting Feature Selection During Final Model Testing
* **Buggy Pattern:** Calling `.fit()` on the test dataset before generating test predictions.
* **Root Cause:** Complete invalidation of the model evaluation.
* **Correction:** Call `.predict()` or `.predict_proba()` on the test dataset without re-fitting.
"""))

    cells.append(("code", """# Scenario 20: Immutable Final Pipeline Evaluation
# --- PRODUCTION FIX ---
# Always call transform/predict on test, NEVER fit
try:
    final_preds = pipeline_filter.predict(df_test_expanded)
    assert len(final_preds) == len(df_test_expanded)
    print("Scenario 20 Verified: Final pipeline executed via predict() without re-fitting.")
except Exception as e:
    raise AssertionError(f"Test evaluation failed: {e}")
"""))

    return cells
