"""
part05_pipelines_tuning_importance.py
Sections I, J, K, and L for Week 10 Day 67:
- Section I: Leakage-Safe Preprocessing and Pipelines
- Section J: Model Evaluation and Comparison
- Section K: Cross-Validation and Hyperparameter Tuning
- Section L: Feature Importance and Interpretation (MDI, Permutation, PDP)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # SECTION I MARKDOWN: Leakage-Safe Preprocessing and Pipelines
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section I — Leakage-Safe Preprocessing and Pipelines

### I.1 Ensemble Pipeline Architecture

Even though decision trees and their ensembles are invariant to monotonic scaling of numerical features, real-world enterprise tabular datasets contain:
1. Missing values that must be imputed before model fitting.
2. High-cardinality and nominal string categorical features that must be encoded.
3. Ratios and derived business metrics.

If imputation or encoding statistics (such as the median of a column or categorical frequency dictionaries) are computed across the full dataset prior to train/validation splitting, holdout distribution characteristics leak into the training process. This creates **optimistically biased validation performance** that degrades upon production deployment.

To prevent leakage, all transformations must be wrapped inside a scikit-learn `Pipeline` alongside a `ColumnTransformer`.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 1: Leakage-Safe Pipeline Construction
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section I Code: Building a Leakage-Safe Pipeline with ColumnTransformer and Random Forest
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# Generate synthetic dataset with mixed types and missing values
rng = np.random.default_rng(42)
n_samples = 1500

num_feat1 = rng.normal(50, 15, size=n_samples)
num_feat2 = rng.exponential(10, size=n_samples)
cat_feat1 = rng.choice(['Tier_1', 'Tier_2', 'Tier_3'], p=[0.5, 0.3, 0.2], size=n_samples)
cat_feat2 = rng.choice(['Direct', 'Partner', 'Organic'], p=[0.4, 0.3, 0.3], size=n_samples)

# Ground truth probability
logits = -1.5 + 0.02 * num_feat1 - 0.05 * num_feat2 + (cat_feat1 == 'Tier_1') * 0.8
probs = 1.0 / (1.0 + np.exp(-logits))
y_mixed = rng.binomial(1, probs)

df_mixed = pd.DataFrame({
    'num_1': num_feat1,
    'num_2': num_feat2,
    'cat_1': cat_feat1,
    'cat_2': cat_feat2,
    'target': y_mixed
})

# Inject 5% missing values
df_mixed.loc[rng.uniform(0, 1, size=n_samples) < 0.05, 'num_1'] = np.nan
df_mixed.loc[rng.uniform(0, 1, size=n_samples) < 0.04, 'cat_1'] = np.nan

X_m = df_mixed.drop(columns=['target'])
y_m = df_mixed['target']

# Strict train/test split BEFORE any preprocessing
X_m_tr, X_m_te, y_m_tr, y_m_te = train_test_split(X_m, y_m, test_size=0.3, stratify=y_m, random_state=42)

# Define column groups
numeric_cols = ['num_1', 'num_2']
categorical_cols = ['cat_1', 'cat_2']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', SimpleImputer(strategy='median'), numeric_cols),
        ('cat', Pipeline([
            ('imp', SimpleImputer(strategy='most_frequent')),
            ('ohe', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), categorical_cols)
    ]
)

rf_pipeline = Pipeline([
    ('prep', preprocessor),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1))
])

# Fit strictly on training folds
rf_pipeline.fit(X_m_tr, y_m_tr)
test_auc = roc_auc_score(y_m_te, rf_pipeline.predict_proba(X_m_te)[:, 1])

print("Leakage-Safe Ensemble Pipeline Trained Successfully!")
print(f"Test ROC-AUC Score: {test_auc:.4f}")
"""))

    # -------------------------------------------------------------------------
    # SECTIONS J & K MARKDOWN: Model Evaluation, Comparison & Tuning
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Sections J & K — Model Evaluation, Comparison, and Tuning

### J.1 Beyond Accuracy in Ensemble Evaluation

In real-world applications with imbalanced targets (e.g. 5% fraud or 15% churn):
- **Accuracy is Deceptive**: Predicting the majority class achieves 95% accuracy while completely failing to detect fraud.
- **Precision vs. Recall**:
  - $\text{Precision} = \frac{TP}{TP + FP}$: Purity of positive alarms.
  - $\text{Recall} = \frac{TP}{TP + FN}$: Completeness of positive identification.
- **ROC-AUC & PR-AUC**: Area under the ROC curve measures discrimination across all possible decision thresholds, while PR-AUC focuses specifically on minority class capture.

---

### K.1 Leakage-Safe Tuning via Cross-Validation

Hyperparameter tuning must never evaluate candidate configurations on the final test set.
Using `StratifiedKFold` inside `GridSearchCV` ensures that each fold maintains identical class proportions while keeping the holdout test set completely sequestered.
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 2: GridSearchCV Hyperparameter Tuning
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section K Code: Leakage-Safe GridSearchCV Tuning for Random Forest
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report, roc_auc_score

param_grid = {
    'rf__n_estimators': [50, 100],
    'rf__max_depth': [5, 10, None],
    'rf__min_samples_leaf': [2, 10],
    'rf__max_features': ['sqrt', 1.0]
}

cv_strat = StratifiedKFold(n_splits=4, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=cv_strat,
    n_jobs=-1
)

grid_search.fit(X_m_tr, y_m_tr)

print("GridSearchCV Model Optimization Complete:")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV ROC-AUC: {grid_search.best_score_:.4f}")

# Final unbiased evaluation on sequestered test set
best_pipe = grid_search.best_estimator_
y_m_te_probs = best_pipe.predict_proba(X_m_te)[:, 1]
print(f"Audited Test ROC-AUC: {roc_auc_score(y_m_te, y_m_te_probs):.4f}")
"""))

    # -------------------------------------------------------------------------
    # SECTION L MARKDOWN: Feature Importance and Interpretation
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Section L — Feature Importance and Interpretation

### L.1 MDI vs. Permutation Importance vs. Partial Dependence

1. **Mean Decrease in Impurity (MDI)**:
   Averages the impurity reduction achieved by each feature across all trees in the ensemble.
   - *Limitation*: Heavy cardinality bias toward high-cardinality continuous features.
2. **Permutation Feature Importance (MDA)**:
   Measures the drop in model score on a held-out validation set when values of feature $j$ are randomly shuffled.
   - *Advantage*: Unbiased evaluation on unseen data.
3. **Partial Dependence Plots (PDP)**:
   Visualizes the marginal effect of one or two features on the predicted target outcome, averaging over the joint distribution of all other features:
   $$\bar{f}(x_S) = \frac{1}{n} \sum_{i=1}^n f(x_S, x_{C,i})$$
"""))
    # -------------------------------------------------------------------------
    # CODE CELL 3: Feature Importance and Partial Dependence Plot
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Section L Code: Permutation Feature Importance and Partial Dependence Plot
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

# Extract fitted Random Forest model and transform training data
prep_step = best_pipe.named_steps['prep']
rf_step = best_pipe.named_steps['rf']
X_tr_trans = prep_step.transform(X_m_tr)
X_te_trans = prep_step.transform(X_m_te)
feature_names = prep_step.get_feature_names_out()

# Permutation Importance on Test Set
perm_res = permutation_importance(rf_step, X_te_trans, y_m_te, n_repeats=10, random_state=42, scoring='roc_auc')

# Figure L.1: Permutation Feature Importance Bar Chart
plt.figure(figsize=(9, 5))
plt.barh(feature_names, perm_res.importances_mean)
plt.xlabel("Mean Drop in ROC-AUC")
plt.title("Figure L.1: Permutation Feature Importance on Holdout Test Data")
plt.show()

# Figure L.2: Partial Dependence Plot for First Numeric Feature
fig, ax = plt.subplots(figsize=(8, 5))
PartialDependenceDisplay.from_estimator(rf_step, X_tr_trans, features=[0], feature_names=feature_names, ax=ax)
plt.title("Figure L.2: Partial Dependence of Prediction on Feature num_1")
plt.show()
"""))

    return cells
