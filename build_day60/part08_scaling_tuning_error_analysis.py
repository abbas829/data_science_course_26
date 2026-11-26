"""
part08_scaling_tuning_error_analysis.py
Chapter 13: Feature Scaling and Model Sensitivity
Chapter 14: Hyperparameters and Basic Model Tuning
Chapter 15: Error Analysis and Model Diagnostics
"""

def get_cells():
    cells = []
    
    # Chapter 13 Markdown: Feature Scaling & Model Sensitivity
    cells.append(("markdown", r"""# Chapter 13: Feature Scaling and Model Sensitivity

## 1. Concept and Definition
**Feature Scaling** is the numerical transformation of independent feature distributions so that all variables share a comparable scale and dispersion.

The most widely utilized scaling method is **Standardization (Z-score normalization)**:
$$z = \frac{x - \mu}{\sigma}$$
where $\mu$ is the empirical training mean and $\sigma$ is the empirical training standard deviation.

## 2. Algorithmic Sensitivity to Scale
Not all machine learning algorithms require feature scaling. Understanding which models are scale-sensitive is essential for efficient pipeline design:

| Model Family | Scale Sensitive? | Mathematical Mechanism / Why |
| :--- | :--- | :--- |
| **Regularized Linear Models (`Ridge`, `Lasso`, `ElasticNet`)** | **YES (Critical)** | The penalty $\alpha \sum \beta_j^2$ or $\alpha \sum \|\beta_j\|$ treats all coefficient magnitudes identically. Unscaled features with large raw values have tiny coefficients and escape penalization, while features with small raw values are excessively penalized. |
| **Logistic Regression (with default $L_2$ regularization)** | **YES (Critical)** | Penalizes weight vector $\|\mathbf{w}\|_2^2$; optimization algorithms (L-BFGS) struggle with poorly conditioned Hessian matrices on unscaled inputs. |
| **Distance-Based Algorithms ($K$-NN, SVMs, $K$-Means)** | **YES (Catastrophic)** | Euclidean distance $d(\mathbf{x}_a, \mathbf{x}_b) = \sqrt{\sum (x_{aj} - x_{bj})^2}$ is completely dominated by the feature with the largest numerical variance (e.g., income in dollars vs. age in years). |
| **Decision Trees & Random Forests** | **NO (Invariant)** | Splits evaluate $x_j \le c$. Because any strictly monotonic transformation preserves rank order, splits and impurity gains remain 100% mathematically identical. |

## 3. Empirical Verification: Scaled vs. Unscaled Workflows
We demonstrate this principle empirically by comparing `Ridge` and `DecisionTreeRegressor` on raw unscaled features versus standardized features.
"""))

    # Chapter 13 Code: Empirical Demonstration
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Empirical Scale Sensitivity Test: Ridge vs. Decision Tree
# -------------------------------------------------------------------------
# 1. Unscaled Ridge
ridge_unscaled = Ridge(alpha=100.0, random_state=SEED)
ridge_unscaled.fit(X_house_train, y_house_train)
p_ridge_unscaled = ridge_unscaled.predict(X_house_val)
m_ridge_unscaled = compute_regression_metrics(y_house_val, p_ridge_unscaled)

# 2. Scaled Ridge (Inside Pipeline to prevent leakage)
pipe_ridge_scaled = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Ridge(alpha=100.0, random_state=SEED))
])
pipe_ridge_scaled.fit(X_house_train, y_house_train)
p_ridge_scaled = pipe_ridge_scaled.predict(X_house_val)
m_ridge_scaled = compute_regression_metrics(y_house_val, p_ridge_scaled)

# 3. Unscaled Decision Tree
dt_unscaled = DecisionTreeRegressor(max_depth=5, random_state=SEED)
dt_unscaled.fit(X_house_train, y_house_train)
p_dt_unscaled = dt_unscaled.predict(X_house_val)
m_dt_unscaled = compute_regression_metrics(y_house_val, p_dt_unscaled)

# 4. Scaled Decision Tree
pipe_dt_scaled = Pipeline([
    ('scaler', StandardScaler()),
    ('model', DecisionTreeRegressor(max_depth=5, random_state=SEED))
])
pipe_dt_scaled.fit(X_house_train, y_house_train)
p_dt_scaled = pipe_dt_scaled.predict(X_house_val)
m_dt_scaled = compute_regression_metrics(y_house_val, p_dt_scaled)

df_scaling_test = pd.DataFrame([
    {'Algorithm': 'Ridge (alpha=100)', 'Workflow': 'Unscaled', 'RMSE ($)': m_ridge_unscaled['RMSE'], 'R2': m_ridge_unscaled['R2']},
    {'Algorithm': 'Ridge (alpha=100)', 'Workflow': 'StandardScaler', 'RMSE ($)': m_ridge_scaled['RMSE'], 'R2': m_ridge_scaled['R2']},
    {'Algorithm': 'Decision Tree (depth=5)', 'Workflow': 'Unscaled', 'RMSE ($)': m_dt_unscaled['RMSE'], 'R2': m_dt_unscaled['R2']},
    {'Algorithm': 'Decision Tree (depth=5)', 'Workflow': 'StandardScaler', 'RMSE ($)': m_dt_scaled['RMSE'], 'R2': m_dt_scaled['R2']}
])

print("Empirical Verification of Feature Scaling Sensitivity:")
display(df_scaling_test.round(3))

# Strict assertion: Decision tree scaled and unscaled predictions are identical
np.testing.assert_allclose(
    p_dt_unscaled, p_dt_scaled, atol=1e-5,
    err_msg="Decision tree predictions diverged upon scaling!"
)
print("Verified: Decision tree predictions are 100% mathematically invariant to feature scaling.")
"""))

    # Chapter 14 Markdown: Hyperparameters & Model Tuning
    cells.append(("markdown", r"""# Chapter 14: Hyperparameters and Basic Model Tuning

## 1. Concept and Definition
* **Model Parameters ($\theta$):** Internal coefficients and weights learned directly from data by minimizing empirical loss during `.fit()`.
* **Hyperparameters ($\lambda$):** External structural configurations specified by the engineer before training begins. Hyperparameters dictate model capacity, regularization strength, and learning dynamics.

**Hyperparameter Tuning** is the systematic exploration of the hyperparameter configuration space $\Lambda$ to find $\lambda^*$ that maximizes cross-validated generalization performance:

$$\lambda^* = \arg\max_{\lambda \in \Lambda} \frac{1}{K} \sum_{k=1}^K \mathcal{S}\left(\mathcal{A}(\mathcal{D}_{\text{train}}^{(k)}, \lambda), \mathcal{F}_k\right)$$

## 2. Exhaustive Grid Search (`GridSearchCV`)
`GridSearchCV` evaluates the Cartesian product of user-specified parameter values using internal $K$-fold cross-validation.

### Critical Rules for Tuning:
1. **Tune Exclusively on the Development Partition:** Never expose the final test set to `GridSearchCV`.
2. **`best_score_` is NOT a Test Score:** The `best_score_` attribute is the mean cross-validation score across the internal folds. It remains an estimate and can still suffer from minor selection bias.
3. **Keep Search Grids Computationally Feasible:** Avoid combinatorial explosion by focusing on the most influential hyperparameters.
"""))

    # Chapter 14 Code: GridSearchCV
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Hyperparameter Tuning on Customer Churn Random Forest
# -------------------------------------------------------------------------
# Candidate pipeline for classification
rf_pipeline = Pipeline([
    ('preprocessor', preprocessor_churn),
    ('rf', RandomForestClassifier(random_state=SEED, n_jobs=-1))
])

# Define a focused, efficient parameter grid
param_grid = {
    'rf__n_estimators': [30, 60],
    'rf__max_depth': [4, 6, 8],
    'rf__min_samples_split': [5, 10]
}

# 3-Fold Stratified CV grid search optimized for ROC-AUC
grid_search = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=param_grid,
    scoring='roc_auc',
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED),
    n_jobs=-1,
    return_train_score=False
)

print("Executing GridSearchCV on Customer Churn Development Partition...")
grid_search.fit(X_churn_dev, y_churn_dev)

print("\nTuning Results:")
print(f"  Best ROC-AUC (Internal 3-Fold CV): {grid_search.best_score_:.4f}")
print(f"  Best Hyperparameter Configuration : {grid_search.best_params_}")

# Extract best estimator and evaluate on validation partition
best_rf_pipe = grid_search.best_estimator_
val_pred_best = best_rf_pipe.predict(X_churn_val)
val_prob_best = best_rf_pipe.predict_proba(X_churn_val)[:, 1]

m_best_rf = compute_classification_metrics(y_churn_val, val_pred_best, val_prob_best)
print("\nTuned Random Forest Performance on Validation Set:")
for k, v in m_best_rf.items():
    print(f"  {k:10s}: {v:8.4f}")
"""))

    # Chapter 15 Markdown: Error Analysis and Model Diagnostics
    cells.append(("markdown", r"""# Chapter 15: Error Analysis and Model Diagnostics

## 1. Concept and Definition
**Error Analysis** is the systematic, post-training diagnostic inspection of model failures, large residuals, and false predictions to uncover patterns of vulnerability, data quality defects, or structural model inadequacies.

Data science practitioners do not stop at summary statistics like $R^2$ or ROC-AUC. Aggregate metrics can easily conceal severe, localized failures in critical operational subgroups.

## 2. Regression Diagnostics: Residual Outliers and Segment Bias
For regression models, we identify observations where the absolute error exceeds two standard deviations of the residuals:
$$|e_i| = |y_i - \hat{y}_i| > 2 \times \text{RMSE}$$
We then audit these outlier records across feature dimensions (e.g., extreme living area, old homes, or remote properties).

## 3. Classification Diagnostics: False Positives vs. False Negatives
For classification models, we partition prediction errors into:
* **False Positives (Type I):** Retained customers whom the model falsely flagged as churners.
* **False Negatives (Type II):** Churned customers who slipped past the model undetected.
"""))

    # Chapter 15 Code: Regression Residual Audit
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Regression Error Analysis on House Prices (Linear Regression)
# -------------------------------------------------------------------------
df_val_house_analysis = X_house_val.copy()
df_val_house_analysis['actual_price'] = y_house_val
df_val_house_analysis['predicted_price'] = y_val_house_pred
df_val_house_analysis['residual'] = residuals_val
df_val_house_analysis['abs_error'] = np.abs(residuals_val)

# Identify severe prediction errors (|residual| > 2 * RMSE)
rmse_threshold = 2.0 * metrics_reg_ols['RMSE']
outlier_errors = df_val_house_analysis[df_val_house_analysis['abs_error'] > rmse_threshold]

print(f"Regression Error Audit: Found {len(outlier_errors)} outliers with |error| > 2*RMSE (${rmse_threshold:,.2f})")
print("Top 5 Worst House Price Predictions:")
display(outlier_errors.sort_values(by='abs_error', ascending=False).head(5).round(2))
"""))

    # Chapter 15 Code: Classification Error Audit
    cells.append(("code", r"""# -------------------------------------------------------------------------
# Classification Error Analysis on Customer Churn
# -------------------------------------------------------------------------
df_val_churn_analysis = X_churn_val.copy()
df_val_churn_analysis['actual_churn'] = y_churn_val
df_val_churn_analysis['predicted_prob'] = y_val_churn_prob
df_val_churn_analysis['predicted_label'] = y_val_churn_pred

# Classify outcomes
def label_outcome(row):
    if row['actual_churn'] == 1 and row['predicted_label'] == 1:
        return 'TP'
    elif row['actual_churn'] == 0 and row['predicted_label'] == 0:
        return 'TN'
    elif row['actual_churn'] == 0 and row['predicted_label'] == 1:
        return 'FP'
    else:
        return 'FN'

df_val_churn_analysis['outcome_type'] = df_val_churn_analysis.apply(label_outcome, axis=1)

print("Classification Outcome Frequency Distribution:")
print(df_val_churn_analysis['outcome_type'].value_counts())

# Audit error rates across Contract Types
contract_error_audit = df_val_churn_analysis.groupby('contract_type')['outcome_type'].value_counts(normalize=True).unstack().fillna(0)
print("\nOutcome Breakdown by Contract Type:")
display(contract_error_audit.round(3))
"""))

    cells.append(("markdown", r"""### 15.1 Diagnostic Caveats
* **Error Analysis Identifies Priorities, Not Proof of Causality:** Finding that False Negatives are concentrated in Month-to-Month contracts shows where the model struggles, but does not prove why.
* **Strict Prohibition:** Never tweak features or models to fix individual test-set errors! Error analysis is performed strictly on training and validation partitions.
"""))

    return cells
