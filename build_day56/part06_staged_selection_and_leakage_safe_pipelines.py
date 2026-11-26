"""
part06_staged_selection_and_leakage_safe_pipelines.py
Week 8 Day 56: Feature Selection & Complete Feature Engineering Capstone
Covers:
- Part 12: Feature Selection After Feature Engineering (Candidate Generation & Staged 6-Stage Selection Funnel)
- Part 13: Leakage-Safe Feature-Selection Pipelines (3 Complete Pipelines & Strict Unit Assertions)
"""

from typing import List, Tuple, Dict, Any

def get_cells() -> List[Tuple[str, str]]:
    cells: List[Tuple[str, str]] = []

    # -------------------------------------------------------------------------
    # PART 12: Feature Selection After Feature Engineering
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 12: Feature Selection After Feature Engineering

In Days 50–55, we learned how to generate domain-driven features: ratios, cyclical harmonics, rolling entity aggregates, interaction crosses, and polynomial terms.

However, generating features without constraints creates **feature explosion**. If a dataset with 20 features undergoes degree-2 polynomial expansion and all pairwise categorical crosses, the feature space expands to thousands of columns, dramatically increasing runtime, memory, and overfitting risk.

### The Staged 6-Stage Selection Funnel
To tame this expansion, we apply a disciplined multi-stage selection funnel:
* **Stage A — Domain & Leakage Review:** Eliminate high-cardinality sequence keys, future-dated columns, and target proxies.
* **Stage B — Data Quality & Constant Filtering:** Drop columns with zero variance ($\tau = 0.0$) or extreme near-constants ($> 99.95\%$ modal value).
* **Stage C — Redundancy & Collinearity Pruning:** Identify pairwise correlations $|r| \ge 0.85$ and drop the less predictive feature using a target-correlation retention policy.
* **Stage D — Statistical & Information Screening:** Apply univariate filters (ANOVA $F$-test, Mutual Information, Chi-Square) to prune the bottom $30\%$ of uninformative features.
* **Stage E — Model-Based Embedded Selection:** Use $L_1$ Lasso or tree-based `SelectFromModel` to eliminate features that contribute zero marginal gain given the presence of other features.
* **Stage F — Validation-Based Ablation:** Validate the performance impact of removing entire feature groups (e.g., interaction terms vs. baseline).

---

### Step 1: Feature Expansion Transformer
We create a custom, scikit-learn compatible `CapstoneFeatureExpander` that creates point-in-time domain features without touching the target.
"""))

    cells.append(("code", """# Custom Domain Feature Expander (Points-in-Time Correct)
class CapstoneFeatureExpander(BaseEstimator, TransformerMixin):
    \"\"\"
    Engineers domain ratios, cyclical temporal harmonics, and interactions.
    Strictly point-in-time correct; operates purely on inputs available at t_0.
    \"\"\"
    def __init__(self, epsilon: float = 1e-4):
        self.epsilon = epsilon
        
    def fit(self, X: pd.DataFrame, y=None):
        return self  # Stateless transformation
        
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("Input X must be a pandas DataFrame")
            
        X_out = X.copy()
        
        # 1. Domain Numerical Ratios
        X_out['amount_to_avg_ratio'] = (X_out['amount'] / (X_out['historical_avg_amount'] + self.epsilon)).round(3)
        X_out['amount_to_income_ratio'] = (X_out['amount'] / (X_out['customer_income'] / 12.0 + self.epsilon)).round(5)
        X_out['amount_deviation'] = (X_out['amount'] - X_out['historical_avg_amount']).round(2)
        
        # 2. Temporal Harmonics (Sine/Cosine Cyclical Encodings)
        hour = X_out['hour_of_day']
        X_out['hour_sin'] = np.sin(2.0 * np.pi * hour / 24.0).round(4)
        X_out['hour_cos'] = np.cos(2.0 * np.pi * hour / 24.0).round(4)
        X_out['is_night'] = ((hour >= 0) & (hour <= 5)).astype(int)
        
        # 3. High-Risk Velocity Interactions
        X_out['velocity_risk'] = (X_out['amount'] / (X_out['time_since_prev_txn_hours'] + 0.1)).round(3)
        X_out['night_amount_interaction'] = (X_out['amount'] * X_out['is_night']).round(2)
        X_out['night_ratio_interaction'] = (X_out['amount_to_avg_ratio'] * X_out['is_night']).round(3)
        
        # 4. Non-Linear Polynomial Terms
        X_out['log_amount'] = np.log1p(np.maximum(0, X_out['amount'])).round(3)
        X_out['log_tenure'] = np.log1p(np.maximum(0, X_out['account_tenure_days'])).round(3)
        
        return X_out

# Test Feature Expander on Training Partition
expander = CapstoneFeatureExpander()
df_train_expanded = expander.transform(df_train_sanitized)
df_val_expanded = expander.transform(df_val_sanitized)
df_test_expanded = expander.transform(df_test_sanitized)

print(f"Original Feature Count : {df_train_sanitized.shape[1]}")
print(f"Expanded Feature Count : {df_train_expanded.shape[1]}")
print(f"New Engineered Features: {[c for c in df_train_expanded.columns if c not in df_train_sanitized.columns]}")
"""))

    # -------------------------------------------------------------------------
    # PART 13: Leakage-Safe Feature-Selection Pipelines
    # -------------------------------------------------------------------------
    cells.append(("markdown", """## Part 13: Leakage-Safe Feature-Selection Pipelines

To guarantee zero leakage during cross-validation, hyperparameter tuning, and production inference, preprocessing and feature selection must be packaged into unified Scikit-learn `Pipeline` objects.

### Designing the Three Candidate Pipelines
We construct three production pipelines to benchmark alternative feature selection paradigms:

1. **Pipeline 1 — Baseline Preprocessing & Model:**
   * Imputation $\to$ Standard Scaling / One-Hot Encoding $\to$ HistGradientBoostingClassifier (No automated selection; uses all features).
2. **Pipeline 2 — Preprocessing + Statistical Filter Selection:**
   * Imputation $\to$ Scaling / Encoding $\to$ `SelectPercentile(score_func=f_classif, percentile=70)` $\to$ HistGradientBoostingClassifier.
3. **Pipeline 3 — Preprocessing + Embedded Selection (Regularized Lasso):**
   * Imputation $\to$ Scaling / Encoding $\to$ `SelectFromModel(LogisticRegression(penalty='l1', solver='saga'))` $\to$ HistGradientBoostingClassifier.

---

### Critical Safeguards: Point-in-Time Correctness
> [!CAUTION]
> **Why Pipelines Cannot Fix Upstream Historical Aggregations:**
> A scikit-learn pipeline operates on the tabular matrix passed into its `fit` or `transform` methods. If an upstream feature engineering SQL query or Pandas function calculated `historical_avg_amount` using transactions from *after* the authorization timestamp $t_0$, the data is already contaminated.
>
> A pipeline cannot detect or un-bake temporal contamination that occurred during upstream data extraction. Historical entity tables must enforce strict `WHERE transaction_time < current_event_time` point-in-time joins.
"""))

    cells.append(("code", """# Building Three Production-Grade Leakage-Safe Pipelines
from sklearn.feature_selection import SelectPercentile, f_classif, SelectFromModel

# Define All Numerical and Categorical Predictor Names from Expanded DataFrame
feature_cols = [c for c in df_train_expanded.columns if c != 'is_fraud']
expanded_num_cols = df_train_expanded[feature_cols].select_dtypes(include=[np.number]).columns.tolist()
expanded_cat_cols = df_train_expanded[feature_cols].select_dtypes(include=['object', 'category']).columns.tolist()

# 1. Base Preprocessor for Expanded Features
expanded_preprocessor = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), expanded_num_cols),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ]), expanded_cat_cols)
    ],
    remainder='drop'
)

# Pipeline 1: Baseline (No Selection) + HistGradientBoosting
pipeline_baseline = Pipeline([
    ('prep', expanded_preprocessor),
    ('clf', HistGradientBoostingClassifier(max_iter=50, random_state=GLOBAL_SEED))
])

# Pipeline 2: Statistical Filter Selection (Select Top 70% Percentile via ANOVA F) + HistGBM
pipeline_filter = Pipeline([
    ('prep', expanded_preprocessor),
    ('select_filter', SelectPercentile(score_func=f_classif, percentile=70)),
    ('clf', HistGradientBoostingClassifier(max_iter=50, random_state=GLOBAL_SEED))
])

# Pipeline 3: Embedded Selection (L1-Lasso SelectFromModel) + HistGBM
embedded_selector = SelectFromModel(
    estimator=LogisticRegression(penalty='l1', C=0.2, solver='saga', max_iter=200, random_state=GLOBAL_SEED),
    threshold='mean'
)

pipeline_embedded = Pipeline([
    ('prep', expanded_preprocessor),
    ('select_embedded', embedded_selector),
    ('clf', HistGradientBoostingClassifier(max_iter=50, random_state=GLOBAL_SEED))
])

print("Pipelines successfully defined.")
"""))

    cells.append(("markdown", """### Pipeline Verification & Structural Unit Tests
Before fitting models, we run explicit code-level unit tests verifying:
1. Target column is strictly excluded from predictor matrices.
2. Transformers fit solely on training data.
3. Transform applies seamlessly to validation data without shape mismatches.
4. Unseen categorical levels in future data do not throw exceptions.
"""))

    cells.append(("code", """# Code-Level Unit Assertions Verifying Pipeline Integrity
X_train_exp = df_train_expanded[feature_cols]
y_train_exp = df_train_expanded['is_fraud']

X_val_exp = df_val_expanded[feature_cols]
y_val_exp = df_val_expanded['is_fraud']

# Test 1: Verify target exclusion
assert 'is_fraud' not in X_train_exp.columns, "UNIT TEST FAILED: Target detected in training features!"
assert 'is_fraud' not in X_val_exp.columns, "UNIT TEST FAILED: Target detected in validation features!"

# Test 2: Fit preprocessor on Train and transform Train & Val
X_train_trans = expanded_preprocessor.fit_transform(X_train_exp)
X_val_trans = expanded_preprocessor.transform(X_val_exp)

assert X_train_trans.shape[1] == X_val_trans.shape[1], "UNIT TEST FAILED: Transformed feature dimensions mismatch!"
assert not np.isnan(X_train_trans).any(), "UNIT TEST FAILED: NaN values detected in transformed training matrix!"
assert not np.isnan(X_val_trans).any(), "UNIT TEST FAILED: NaN values detected in transformed validation matrix!"

# Test 3: Unseen Category Robustness Check
unseen_row = X_val_exp.iloc[[0]].copy()
unseen_row['merchant_category'] = 'never_before_seen_alien_category'
unseen_row['device_type'] = 'quantum_computer_os'

try:
    unseen_trans = expanded_preprocessor.transform(unseen_row)
    assert unseen_trans.shape[1] == X_train_trans.shape[1], "Dimensions altered by unseen category!"
    print("UNIT TEST 3 PASSED: OneHotEncoder safely ignored unseen categories without crashing.")
except Exception as e:
    raise AssertionError(f"UNIT TEST 3 FAILED: Pipeline crashed on unseen category: {e}")

print("ALL PIPELINE INTEGRITY UNIT TESTS PASSED.")
"""))

    return cells
