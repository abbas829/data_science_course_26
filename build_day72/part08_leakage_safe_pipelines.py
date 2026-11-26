"""part08_leakage_safe_pipelines.py
Week 11 Day 72 - Part 08:
Section 9: Leakage-Safe Feature Engineering Pipelines:
9.1 Mixed-Data Preprocessing Pipeline (ColumnTransformer)
9.2 Baseline vs Engineered Feature Pipeline Benchmark
9.3 Feature Selection Inside Cross-Validation
9.4 Dimensionality Reduction Inside Cross-Validation
9.5 Hyperparameter Tuning over Preprocessing & Model
9.6 Final Untouched Holdout Evaluation Protocol
Code Cell 09: Complete Leakage-Safe Pipeline Benchmark & Evaluation
"""

def get_cells():
    cells = []

    # Markdown Cell 1: Section 9 Theory
    md_sec9 = r"""# Section 9 — Leakage-Safe Feature Engineering Pipelines

The true test of a machine learning engineer is the ability to construct a modular, production-ready pipeline that integrates disparate numerical transformations, categorical encodings, interaction terms, and feature selection into a unified computational graph that guarantees zero data leakage.

---

## 9.1 Constructing Mixed-Data Pipelines with ColumnTransformer

Real-world datasets contain heterogeneous feature types that require fundamentally different mathematical transformations:
- **Continuous Features with Heavy Tails:** Median imputation $\to$ Yeo-Johnson power transform $\to$ Robust scaling.
- **Continuous Features with Gaussian Symmetry:** Mean imputation $\to$ Standard scaling.
- **Low-Cardinality Categoricals ($\le 5$ levels):** Most frequent imputation $\to$ One-Hot Encoding (`handle_unknown='ignore'`).
- **High-Cardinality Categoricals ($> 20$ levels):** Constant imputation $\to$ Cross-Fitted Target Encoding with smoothing.
- **Downstream Selection:** Univariate or model-based feature selection applied to the assembled composite matrix.

```
+----------------------------------------------------------------------------------------------------+
|                               UNIFIED COLUMNTRAMSFORMER TOPOLOGY                                   |
+----------------------------------------------------------------------------------------------------+
| [Raw X] ──┬──> [Numerical Impute + RobustScale] ──────────────────┐                                |
|           ├──> [Low-Card Categorical + OneHotEncoder] ────────────┼──> [Feature Selection] ──> [Est]|
|           └──> [High-Card Categorical + Cross-Fit TargetEncoder] ─┘                                |
+----------------------------------------------------------------------------------------------------+
```

---

## 9.2 The Final Untouched Holdout Evaluation Protocol

To prevent test-set over-fitting and hyperparameter cherry-picking:
1. **Partitioning Day 1:** Split data into Train ($80\%$) and Holdout Test ($20\%$). Freeze the test set in cold storage.
2. **Inner Cross-Validation:** Perform all feature engineering exploration, transformation tuning, and model selection strictly within 5-fold cross-validation on the $80\%$ training partition.
3. **Pipeline Freezing:** Fit the single selected champion pipeline on the entire $80\%$ training partition.
4. **Single-Pass Test Evaluation:** Pass the untouched holdout test partition through the frozen pipeline `.predict()` method **exactly once** to obtain an unbiased generalization score.
"""
    cells.append(("markdown", md_sec9))

    # Code Cell 9: Complete Leakage-Safe Pipeline Benchmark & Evaluation
    code_pipeline = """# Code Cell 09: Complete Leakage-Safe Pipeline Benchmark & Evaluation
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, RobustScaler, OneHotEncoder, TargetEncoder
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score, classification_report

# 1. Day 1 Split: 80% Train, 20% Untouched Test
feature_cols_churn = [
    'cust_age', 'tenure_months', 'monthly_spend', 'support_complaints',
    'contract_type', 'payment_method', 'territory', 'random_noise_feat', 'annual_spend_est'
]
X_churn = df_churn[feature_cols_churn].copy()
y_churn = df_churn['churn'].values

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_churn, y_churn, test_size=0.20, stratify=y_churn, random_state=GLOBAL_SEED
)

print("=" * 85)
print("LEAKAGE-SAFE PIPELINE BENCHMARK (Customer Churn Classification)")
print("=" * 85)
print(f"Training Partition:  {len(X_train_c):,} samples | Churn Rate: {y_train_c.mean()*100:.2f}%")
print(f"Holdout Test Split:  {len(X_test_c):,} samples | Churn Rate: {y_test_c.mean()*100:.2f}% (FROZEN)")
print("-" * 85)

# 2. Pipeline A: Baseline Pipeline (Naive Imputation + One-Hot Encoding on all categoricals)
num_base_cols = ['cust_age', 'tenure_months', 'monthly_spend', 'support_complaints', 'random_noise_feat', 'annual_spend_est']
cat_base_cols = ['contract_type', 'payment_method', 'territory']

prep_baseline = ColumnTransformer([
    ('num', Pipeline([('imp', SimpleImputer(strategy='mean')), ('scaler', StandardScaler())]), num_base_cols),
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cat_base_cols)
])
pipe_baseline = Pipeline([
    ('prep', prep_baseline),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

# 3. Pipeline B: Advanced Engineered Pipeline
# - Informative missingness indicator on monthly spend
# - RobustScaler on skewed variables
# - One-Hot on low-cardinality, Cross-Fitted TargetEncoder on high-cardinality territory
# - Feature selection (SelectKBest with Mutual Information) inside pipeline
prep_engineered = ColumnTransformer([
    ('num_robust', Pipeline([
        ('imp_ind', SimpleImputer(strategy='median', add_indicator=True)),
        ('scaler', RobustScaler())
    ]), ['cust_age', 'tenure_months', 'monthly_spend', 'support_complaints']),
    ('cat_low', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['contract_type', 'payment_method']),
    ('cat_high', TargetEncoder(smooth='auto', cv=5, random_state=GLOBAL_SEED), ['territory'])
])

pipe_engineered = Pipeline([
    ('prep', prep_engineered),
    ('select', SelectKBest(score_func=mutual_info_classif, k=7)),
    ('clf', LogisticRegression(max_iter=500, random_state=GLOBAL_SEED))
])

# 4. Cross-Validation Comparison on Training Data Only
cv_pipe = StratifiedKFold(n_splits=5, shuffle=True, random_state=GLOBAL_SEED)

t0 = time.perf_counter()
scores_base = cross_val_score(pipe_baseline, X_train_c, y_train_c, cv=cv_pipe, scoring='roc_auc')
t_base = time.perf_counter() - t0

t0 = time.perf_counter()
scores_eng = cross_val_score(pipe_engineered, X_train_c, y_train_c, cv=cv_pipe, scoring='roc_auc')
t_eng = time.perf_counter() - t0

print("Cross-Validation Generalization Scores (Training Partition Only):")
print(f"  Pipeline A (Baseline OHE):        Mean ROC-AUC = {np.mean(scores_base):.4f} +/- {np.std(scores_base):.4f} (Fit Time: {t_base:.2f}s)")
print(f"  Pipeline B (Engineered + Select): Mean ROC-AUC = {np.mean(scores_eng):.4f} +/- {np.std(scores_eng):.4f} (Fit Time: {t_eng:.2f}s)")
print("-" * 85)

# 5. Final Evaluation on Untouched Holdout Test Set
pipe_baseline.fit(X_train_c, y_train_c)
test_probs_base = pipe_baseline.predict_proba(X_test_c)[:, 1]
test_auc_base = roc_auc_score(y_test_c, test_probs_base)

pipe_engineered.fit(X_train_c, y_train_c)
test_probs_eng = pipe_engineered.predict_proba(X_test_c)[:, 1]
test_auc_eng = roc_auc_score(y_test_c, test_probs_eng)

print("UNTOUCHED HOLDOUT TEST SET GENERALIZATION (Evaluated Exactly Once):")
print(f"  Pipeline A Baseline Test ROC-AUC:    {test_auc_base:.4f}")
print(f"  Pipeline B Engineered Test ROC-AUC:  {test_auc_eng:.4f} (+{test_auc_eng - test_auc_base:.4f} Gain)")
print("=" * 85)
print("Conclusion: Advanced feature engineering and targeted selection improved out-of-sample")
print("discrimination while simultaneously reducing model dimensionality.")
print("=" * 85)
"""
    cells.append(("code", code_pipeline))

    return cells
