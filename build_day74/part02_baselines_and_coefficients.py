"""part02_baselines_and_coefficients.py
Builds Sections 4 and 5:
- Baseline Machine Learning Pipelines (Regression & Classification)
- Evaluation Metrics & Prediction Diagnostics
- Parametric Coefficients (Linear & Logistic) with Transformed Feature Mapping
- Odds Ratios Interpretation & Limitations
- Tree-Based Impurity Feature Importance (MDI) Mechanics & Fallacies
"""

def get_cells():
    cells = []

    # Markdown Cell 4: Section 4 Machine Learning Baselines
    md_baselines = r"""# Section 4 — Machine Learning Baselines: Leakage-Safe Pipelines & Evaluation

To evaluate model explainability tools rigorously, we train two distinct architectures for each task:
1. **An Intrinsic Parametric Model:** Linear Ridge Regression for valuation; L2-penalized Logistic Regression for credit default.
2. **A Non-Parametric Ensemble Model:** Random Forest Regressor and Classifier.

### Leakage-Safe Pipeline Architecture
Preprocessing must be strictly confined to training folds using `scikit-learn` `ColumnTransformer` and `Pipeline`:
- **Numerical Pipeline:** Median imputation (`SimpleImputer(strategy='median')`) followed by standardization (`StandardScaler()`).
- **Categorical Pipeline:** Frequent category imputation (`SimpleImputer(strategy='most_frequent')`) followed by one-hot encoding (`OneHotEncoder(handle_unknown='ignore')`).

```
  [Raw Input Features]
          |
          v
  +--------------------------------------------------------------+
  |                   scikit-learn ColumnTransformer             |
  +--------------------------------------------------------------+
  |  Numerical Features   | Median Imputer -> StandardScaler     |
  |  Categorical Features | Frequent Imputer -> OneHotEncoder    |
  +--------------------------------------------------------------+
          |
          v [Transformed Design Matrix X_trans]
          |
  +--------------------------------------------------------------+
  |              Estimator (Ridge / Logistic / RF)               |
  +--------------------------------------------------------------+
```
"""
    cells.append(("markdown", md_baselines))

    # Code Cell 3: Pipelines, Training & Evaluation
    code_baselines = """# Code Cell 03: Leakage-Safe Pipeline Construction, Training & Baseline Benchmarking
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score, confusion_matrix
)

# =============================================================================
# 1. DATASET A: REGRESSION PIPELINES & EVALUATION
# =============================================================================
X_reg = df_houses.drop(columns=['sale_price_thousands'])
y_reg = df_houses['sale_price_thousands']

X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.20, random_state=GLOBAL_SEED
)

num_cols_reg = ['living_area_sqft', 'bedrooms', 'bathrooms', 'property_age_years', 
                'distance_to_metro_miles', 'lot_size_sqft']
cat_cols_reg = ['neighborhood', 'construction_quality', 'garage_type']

preprocessor_reg = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols_reg),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), cat_cols_reg)
    ]
)

pipe_ridge = Pipeline([
    ('preprocessor', preprocessor_reg),
    ('regressor', Ridge(alpha=10.0, random_state=GLOBAL_SEED))
])

pipe_rf_reg = Pipeline([
    ('preprocessor', preprocessor_reg),
    ('regressor', RandomForestRegressor(n_estimators=100, max_depth=10, random_state=GLOBAL_SEED, n_jobs=-1))
])

pipe_ridge.fit(X_train_reg, y_train_reg)
pipe_rf_reg.fit(X_train_reg, y_train_reg)

y_pred_ridge = pipe_ridge.predict(X_test_reg)
y_pred_rf_reg = pipe_rf_reg.predict(X_test_reg)

metrics_reg = pd.DataFrame({
    'Model': ['Ridge Regression (Parametric)', 'Random Forest (Ensemble)'],
    'Test RMSE ($k)': [np.sqrt(mean_squared_error(y_test_reg, y_pred_ridge)), 
                       np.sqrt(mean_squared_error(y_test_reg, y_pred_rf_reg))],
    'Test MAE ($k)': [mean_absolute_error(y_test_reg, y_pred_ridge), 
                      mean_absolute_error(y_test_reg, y_pred_rf_reg)],
    'Test R2': [r2_score(y_test_reg, y_pred_ridge), 
                r2_score(y_test_reg, y_pred_rf_reg)]
})

# =============================================================================
# 2. DATASET B: CLASSIFICATION PIPELINES & EVALUATION
# =============================================================================
X_clf = df_credit.drop(columns=['default_status'])
y_clf = df_credit['default_status']

X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X_clf, y_clf, test_size=0.20, random_state=GLOBAL_SEED, stratify=y_clf
)

num_cols_clf = ['customer_age', 'annual_income_k', 'debt_to_income_ratio', 
                'credit_utilization_ratio', 'num_missed_payments_2yr', 
                'account_tenure_years', 'irrelevant_noise_feature']
cat_cols_clf = ['employment_type', 'loan_purpose']

preprocessor_clf = ColumnTransformer(
    transformers=[
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler())
        ]), num_cols_clf),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('encoder', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
        ]), cat_cols_clf)
    ]
)

pipe_logistic = Pipeline([
    ('preprocessor', preprocessor_clf),
    ('classifier', LogisticRegression(C=1.0, max_iter=1000, random_state=GLOBAL_SEED))
])

pipe_rf_clf = Pipeline([
    ('preprocessor', preprocessor_clf),
    ('classifier', RandomForestClassifier(n_estimators=100, max_depth=8, random_state=GLOBAL_SEED, n_jobs=-1))
])

pipe_logistic.fit(X_train_clf, y_train_clf)
pipe_rf_clf.fit(X_train_clf, y_train_clf)

y_pred_logit = pipe_logistic.predict(X_test_clf)
y_prob_logit = pipe_logistic.predict_proba(X_test_clf)[:, 1]

y_pred_rf_clf = pipe_rf_clf.predict(X_test_clf)
y_prob_rf_clf = pipe_rf_clf.predict_proba(X_test_clf)[:, 1]

metrics_clf = pd.DataFrame({
    'Model': ['Logistic Regression (Parametric)', 'Random Forest Classifier (Ensemble)'],
    'Accuracy': [accuracy_score(y_test_clf, y_pred_logit), accuracy_score(y_test_clf, y_pred_rf_clf)],
    'Balanced Acc': [balanced_accuracy_score(y_test_clf, y_pred_logit), balanced_accuracy_score(y_test_clf, y_pred_rf_clf)],
    'Precision': [precision_score(y_test_clf, y_pred_logit), precision_score(y_test_clf, y_pred_rf_clf)],
    'Recall': [recall_score(y_test_clf, y_pred_logit), recall_score(y_test_clf, y_pred_rf_clf)],
    'F1 Score': [f1_score(y_test_clf, y_pred_logit), f1_score(y_test_clf, y_pred_rf_clf)],
    'ROC-AUC': [roc_auc_score(y_test_clf, y_prob_logit), roc_auc_score(y_test_clf, y_prob_rf_clf)]
})

print("=" * 80)
print("BASELINE REGRESSION PERFORMANCE (DATASET A: REAL ESTATE VALUATION)")
print("=" * 80)
print(metrics_reg.to_string(index=False))
print("\\n" + "=" * 80)
print("BASELINE CLASSIFICATION PERFORMANCE (DATASET B: CREDIT RISK UNDERWRITING)")
print("=" * 80)
print(metrics_clf.to_string(index=False))
"""
    cells.append(("code", code_baselines))

    # Markdown Cell 5: Section 5 Model Coefficients and MDI
    md_coeffs = r"""# Section 5 — Model Coefficients and Impurity-Based Feature Importance

### 5.1 Linear Model Coefficients
In a standardized multiple linear regression model:
$$\hat{y} = \beta_0 + \sum_{j=1}^{p} \beta_j x_j$$
- **Standardized Slopes:** Because numerical inputs are transformed via `StandardScaler()`, $\beta_j$ represents the expected shift in $\hat{y}$ (in $ thousands) when feature $x_j$ increases by **one standard deviation**, holding all other variables constant.
- **Categorical Dummies:** For one-hot encoded categories with `drop='first'`, the coefficient represents the contrast relative to the baseline omitted reference category.

### 5.2 Logistic Regression & Odds Ratios
In logistic regression, the log-odds of positive default ($Y=1$) is linear:
$$\ln\left(\frac{P(Y=1)}{1 - P(Y=1)}\right) = \beta_0 + \sum_{j=1}^{p} \beta_j x_j$$
Exponentiating both sides yields the **Odds Ratio (OR)**:
$$\text{OR}_j = \exp(\beta_j)$$
- If $\text{OR}_j = 1.65$, a 1-SD increase in feature $j$ increases the default odds by $65\%$, holding other covariates constant.
- **Critical Caveat:** Odds ratios apply to *odds* $\left(\frac{p}{1-p}\right)$, **not** directly to probabilities $p$. At high baseline probabilities, large changes in odds correspond to diminishing shifts in absolute probability.

### 5.3 Tree-Based Impurity Importance (Mean Decrease in Impurity / MDI)
In decision trees and random forests, a feature's importance is computed by summing the weighted impurity decrease (Variance reduction for regression, Gini impurity for classification) across all tree splits on feature $j$:
$$\text{MDI}(x_j) = \frac{1}{N_{\text{trees}}} \sum_{t=1}^{N_{\text{trees}}} \sum_{\tau \in \text{Splits}_t(x_j)} \frac{N_\tau}{N} \Delta I(\tau)$$
#### The Three Fundamental Flaws of MDI
1. **High-Cardinality Bias:** Continuous features and categories with many distinct levels provide more possible split thresholds, artificially inflating MDI regardless of true predictive relevance.
2. **In-Sample Evaluation Bias:** MDI is calculated purely on training splits without out-of-bag validation, rewarding memorization of in-sample noise.
3. **Collinearity Splitting Dilution:** If two features $x_1$ and $x_2$ are highly collinear ($\rho \approx 0.95$), tree algorithms split interchangeably between them, diluting each feature's apparent importance by half.
"""
    cells.append(("markdown", md_coeffs))

    # Code Cell 4: Extract Coefficients & MDI Importance
    code_coeffs = """# Code Cell 04: Transformed Feature Name Recovery, Coefficient Extraction & MDI Audit
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =============================================================================
# 1. EXTRACT TRANSFORMED FEATURE NAMES FROM COLUMNTRANSFORMER
# =============================================================================
def get_feature_names(column_transformer: ColumnTransformer) -> List[str]:
    output_features = []
    for name, pipe, cols in column_transformer.transformers_:
        if name == 'remainder' and pipe == 'drop':
            continue
        if hasattr(pipe, 'named_steps'):
            # It is a Pipeline
            last_step = pipe.steps[-1][1]
            if hasattr(last_step, 'get_feature_names_out'):
                names = last_step.get_feature_names_out(cols)
                output_features.extend(names)
            else:
                output_features.extend(cols)
        elif hasattr(pipe, 'get_feature_names_out'):
            output_features.extend(pipe.get_feature_names_out(cols))
        else:
            output_features.extend(cols)
    return [str(f) for f in output_features]

feature_names_reg = get_feature_names(pipe_ridge.named_steps['preprocessor'])
feature_names_clf = get_feature_names(pipe_logistic.named_steps['preprocessor'])

# =============================================================================
# 2. EXTRACT & INTERPRET RIDGE & LOGISTIC COEFFICIENTS
# =============================================================================
# Regression Coefficients
ridge_coefs = pipe_ridge.named_steps['regressor'].coef_
df_ridge_coef = pd.DataFrame({
    'Feature': feature_names_reg,
    'Coefficient_Beta': ridge_coefs,
    'Abs_Magnitude': np.abs(ridge_coefs)
}).sort_values(by='Abs_Magnitude', ascending=False).reset_index(drop=True)

# Logistic Coefficients & Odds Ratios
logit_coefs = pipe_logistic.named_steps['classifier'].coef_[0]
df_logit_coef = pd.DataFrame({
    'Feature': feature_names_clf,
    'Log_Odds_Beta': logit_coefs,
    'Odds_Ratio_exp_Beta': np.exp(logit_coefs),
    'Abs_Magnitude': np.abs(logit_coefs)
}).sort_values(by='Abs_Magnitude', ascending=False).reset_index(drop=True)

# =============================================================================
# 3. EXTRACT RANDOM FOREST IMPURITY IMPORTANCES (MDI)
# =============================================================================
rf_reg_mdi = pipe_rf_reg.named_steps['regressor'].feature_importances_
df_rf_reg_mdi = pd.DataFrame({
    'Feature': feature_names_reg,
    'MDI_Importance': rf_reg_mdi
}).sort_values(by='MDI_Importance', ascending=False).reset_index(drop=True)

rf_clf_mdi = pipe_rf_clf.named_steps['classifier'].feature_importances_
df_rf_clf_mdi = pd.DataFrame({
    'Feature': feature_names_clf,
    'MDI_Importance': rf_clf_mdi
}).sort_values(by='MDI_Importance', ascending=False).reset_index(drop=True)

print("=" * 80)
print("DATASET A: RIDGE COEFFICIENTS (TOP 6 BY MAGNITUDE)")
print("=" * 80)
print(df_ridge_coef.head(6).to_string(index=False))

print("\\n" + "=" * 80)
print("DATASET B: LOGISTIC REGRESSION ODDS RATIOS (TOP 6 BY MAGNITUDE)")
print("=" * 80)
print(df_logit_coef.head(6).to_string(index=False))

# Figure 3: Linear Regression Standardized Slopes
plt.figure(figsize=(9, 5))
plt.barh(df_ridge_coef['Feature'][:8], df_ridge_coef['Coefficient_Beta'][:8])
plt.gca().invert_yaxis()
plt.title("Dataset A: Standardized Ridge Regression Coefficients ($k per 1-SD shift)")
plt.xlabel("Coefficient Beta ($ thousands)")
plt.grid(True, alpha=0.3)
plt.show()

# Figure 4: Random Forest Classifier MDI Importance
plt.figure(figsize=(9, 5))
plt.barh(df_rf_clf_mdi['Feature'][:8], df_rf_clf_mdi['MDI_Importance'][:8])
plt.gca().invert_yaxis()
plt.title("Dataset B: Random Forest Impurity Importance (MDI / Gini Reduction)")
plt.xlabel("MDI Feature Importance")
plt.grid(True, alpha=0.3)
plt.show()
"""
    cells.append(("code", code_coeffs))

    return cells
