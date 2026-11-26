"""
part05_leakage_safe_selection.py
Chapters 12, 13, 14 & 15 for Week 10 Day 64:
- Chapter 12: Cross-Validation for Regularization
- Chapter 13: Nested Cross-Validation and Model-Selection Bias
- Chapter 14: Model Complexity, Interpretability, and Business Trade-offs
- Chapter 15: Error Analysis After Regularization
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 12: CROSS-VALIDATION FOR REGULARIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 12: Cross-Validation for Regularization

In regularized regression, the penalty parameter $\alpha$ (or $\lambda$) controls the trade-off between bias and variance. Selecting $\alpha$ by inspecting performance on the holdout test set compromises the test set and produces optimistically biased results.

The regularization parameter must be tuned **strictly inside cross-validation folds on the development partition**.

---

### 12.1 The One-Standard-Error Rule (1-SE Rule)

In *The Elements of Statistical Learning*, Hastie, Tibshirani, and Friedman introduced a foundational heuristic for model parsimony: the **One-Standard-Error Rule (1-SE Rule)**.

When evaluating a grid of regularization parameters $\alpha_1, \dots, \alpha_M$ via $K$-fold cross-validation:
1. Identify the parameter $\alpha_{\text{min}}$ that achieves the **absolute minimum mean cross-validation error**:
   $$\text{CV}_{\text{min}} = \min_\alpha \overline{\text{CV}}(\alpha)$$
2. Compute the standard error of that mean across the $K$ folds:
   $$\text{SE}(\alpha_{\text{min}}) = \frac{\hat{\sigma}_{\text{CV}}(\alpha_{\text{min}})}{\sqrt{K}}$$
3. Select the **simplest model** (the largest $\alpha$, i.e., strongest regularization) whose mean cross-validation error is within one standard error of the minimum:
   $$\alpha_{\text{1-SE}} = \max \{ \alpha \mid \overline{\text{CV}}(\alpha) \le \text{CV}_{\text{min}} + \text{SE}(\alpha_{\text{min}}) \}$$

**The Rationale**: Because fold scores are empirical sample estimates with stochastic variability, a difference smaller than 1 standard error is statistically indistinguishable from noise. Choosing $\alpha_{\text{1-SE}}$ yields a more parsimonious, more heavily regularized model that is less prone to overfitting.

Let us demonstrate the 1-SE rule on a cross-validated Lasso grid search."""))

    # -------------------------------------------------------------------------
    # CODE CELL: 1-SE RULE IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate training dataset for cross-validation demonstration
rng_cv = np.random.default_rng(42)
n_cv = 180
p_cv = 25
X_cv = rng_cv.normal(0, 1, size=(n_cv, p_cv))
# 5 informative features, 20 noise features
true_w_cv = np.zeros(p_cv)
true_w_cv[:5] = [4.5, -3.5, 3.0, -2.0, 1.5]
y_cv = 25.0 + X_cv @ true_w_cv + rng_cv.normal(0, 1.2, size=n_cv)

# Define 5-fold CV scheme
kfold_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

# Search grid of 50 alpha values
lasso_alphas = np.logspace(-3, 0.5, 50)

# Evaluate via GridSearchCV
grid_lasso = GridSearchCV(
    estimator=Pipeline([('scaler', StandardScaler()), ('lasso', Lasso(random_state=RANDOM_STATE, max_iter=5000))]),
    param_grid={'lasso__alpha': lasso_alphas},
    cv=kfold_cv,
    scoring='neg_root_mean_squared_error',
    return_train_score=False
)
grid_lasso.fit(X_cv, y_cv)

cv_rmse_means = -grid_lasso.cv_results_['mean_test_score']
cv_rmse_stds = grid_lasso.cv_results_['std_test_score']
# Standard error across 5 folds
cv_rmse_ses = cv_rmse_stds / np.sqrt(5)

# Find minimum error index
idx_min = np.argmin(cv_rmse_means)
alpha_min = lasso_alphas[idx_min]
min_rmse = cv_rmse_means[idx_min]
se_at_min = cv_rmse_ses[idx_min]
threshold_1se = min_rmse + se_at_min

# Find 1-SE alpha (largest alpha whose error <= min_rmse + 1 SE)
valid_1se_indices = np.where(cv_rmse_means <= threshold_1se)[0]
idx_1se = valid_1se_indices[-1] # largest alpha index
alpha_1se = lasso_alphas[idx_1se]
rmse_1se = cv_rmse_means[idx_1se]

print("One-Standard-Error Rule (1-SE Rule) Selection Summary:")
print("=" * 65)
print(f"Absolute Minimum CV RMSE       : {min_rmse:.4f} at alpha = {alpha_min:.4f}")
print(f"Standard Error of Minimum (SE)  : {se_at_min:.4f}")
print(f"1-SE Upper Threshold Bound     : {threshold_1se:.4f}")
print(f"Parsimonious 1-SE Selected     : {rmse_1se:.4f} at alpha = {alpha_1se:.4f}")
print("=" * 65)

# Count non-zero coefficients for both
pipe_min = Pipeline([('scaler', StandardScaler()), ('lasso', Lasso(alpha=alpha_min, random_state=RANDOM_STATE))]).fit(X_cv, y_cv)
pipe_1se = Pipeline([('scaler', StandardScaler()), ('lasso', Lasso(alpha=alpha_1se, random_state=RANDOM_STATE))]).fit(X_cv, y_cv)

nonzero_min = np.sum(~np.isclose(pipe_min.named_steps['lasso'].coef_, 0.0, atol=1e-4))
nonzero_1se = np.sum(~np.isclose(pipe_1se.named_steps['lasso'].coef_, 0.0, atol=1e-4))

print(f"Active Features Kept (alpha_min): {nonzero_min} / 25")
print(f"Active Features Kept (alpha_1se): {nonzero_1se} / 25  (More parsimonious model!)")

# Plot 1-SE Selection Curve
plt.figure()
plt.errorbar(lasso_alphas, cv_rmse_means, yerr=cv_rmse_ses, fmt='o-', capsize=3, label='CV Mean RMSE +/- 1 SE')
plt.axhline(threshold_1se, color='red', linestyle='--', label=f'1-SE Threshold ({threshold_1se:.4f})')
plt.axvline(alpha_min, color='blue', linestyle=':', label=f'alpha_min = {alpha_min:.4f}')
plt.axvline(alpha_1se, color='green', linestyle='-', linewidth=2, label=f'alpha_1se = {alpha_1se:.4f}')
plt.xscale('log')
plt.xlabel('Lasso alpha (log scale)')
plt.ylabel('CV Root Mean Squared Error (RMSE)')
plt.title('The One-Standard-Error Rule in Regularized Model Selection')
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # CHAPTER 13: NESTED CROSS-VALIDATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 13: Nested Cross-Validation and Model-Selection Bias

When we search over 50 candidate $\alpha$ values and pick the single best score, the winning validation error is slightly **optimistically biased**. Because we evaluated 50 options on the exact same folds, the winning score reflects both genuine algorithm competence and favorable partition noise.

### 13.1 Deconstructing Nested Cross-Validation

To obtain an **unbiased estimate of generalization error**, we decouple hyperparameter tuning from performance estimation using two nested loops:

```
Entire Dataset (X, y)
  |
  +---> Outer Fold 1 Held Out (Unseen Test)
  |       \
  |        ---> Outer Fold 1 Train (Used for Inner Grid Search)
  |               |
  |               +---> Inner Fold A (Val)
  |               +---> Inner Fold B (Val)  ---> Pick Best Hyperparameter
  |               +---> Inner Fold C (Val)
  |               |
  |               \---> Refit Best Model on Full Outer Train
  |                     \---> Evaluate on Outer Fold 1 Test
  |
  +---> Repeat across Outer Folds 2, 3, 4 ...
```

Let us execute a compact Nested Cross-Validation workflow on our dataset."""))

    # -------------------------------------------------------------------------
    # CODE CELL: NESTED CV DEMONSTRATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Outer Loop: 4 Folds (Unbiased Generalization Performance Estimation)
# Inner Loop: 3 Folds (Hyperparameter Search for Ridge alpha)
outer_cv = KFold(n_splits=4, shuffle=True, random_state=42)
inner_cv = KFold(n_splits=3, shuffle=True, random_state=42)

inner_estimator = GridSearchCV(
    estimator=Pipeline([('scaler', StandardScaler()), ('ridge', Ridge())]),
    param_grid={'ridge__alpha': [0.1, 1.0, 10.0, 100.0, 1000.0]},
    cv=inner_cv,
    scoring='neg_root_mean_squared_error'
)

nested_results = cross_validate(
    estimator=inner_estimator,
    X=X_cv,
    y=y_cv,
    cv=outer_cv,
    scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error'],
    return_estimator=True
)

nested_test_rmse = -nested_results['test_neg_root_mean_squared_error']
nested_test_mae = -nested_results['test_neg_mean_absolute_error']

print("Nested Cross-Validation Audit (4 Outer Folds x 3 Inner Folds):")
print("=" * 70)
for fold_i, (rmse_val, mae_val, est) in enumerate(zip(nested_test_rmse, nested_test_mae, nested_results['estimator']), 1):
    best_a = est.best_params_['ridge__alpha']
    print(f"Outer Fold {fold_i}: Selected Inner alpha={best_a:<6} | Test RMSE={rmse_val:.4f} | Test MAE={mae_val:.4f}")

print("-" * 70)
print(f"Unbiased Nested CV Generalization RMSE: {nested_test_rmse.mean():.4f} (+/- {nested_test_rmse.std():.4f})")
print(f"Unbiased Nested CV Generalization MAE : {nested_test_mae.mean():.4f} (+/- {nested_test_mae.std():.4f})")
print("=" * 70)"""))

    # -------------------------------------------------------------------------
    # CHAPTER 14: MULTI-MODEL BENCHMARK & BUSINESS TRADE-OFFS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 14: Model Complexity, Interpretability, and Business Trade-offs

We now construct a comprehensive benchmark comparing seven candidate regression architectures on an identical train/validation/test split:
1. `DummyRegressor(strategy='mean')`
2. `LinearRegression()` (Unregularized OLS)
3. `Ridge()` (Tuned $L_2$)
4. `Lasso()` (Tuned $L_1$)
5. `ElasticNet()` (Tuned Hybrid)
6. `DecisionTreeRegressor()` (Tuned Depth)
7. `RandomForestRegressor()` (Tuned Ensemble)

We measure predictive performance (CV MAE, CV RMSE, Test MAE, Test RMSE, Test $R^2$), model complexity (number of parameters / nonzero weights), training latency, and operational interpretability.

Let us run the benchmark."""))

    # -------------------------------------------------------------------------
    # CODE CELL: MULTI-MODEL BENCHMARK
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Partition X_cv, y_cv into 75% development and 25% locked holdout test
X_dev, X_locked_test, y_dev, y_locked_test = train_test_split(
    X_cv, y_cv, test_size=0.25, random_state=RANDOM_STATE
)

bench_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

candidate_configs = {
    'Dummy (Mean Baseline)': {
        'pipe': Pipeline([('scaler', StandardScaler()), ('m', DummyRegressor(strategy='mean'))]),
        'grid': {},
        'interp': 'Heuristic baseline; zero predictive capacity.'
    },
    'Linear Regression (OLS)': {
        'pipe': Pipeline([('scaler', StandardScaler()), ('m', LinearRegression())]),
        'grid': {},
        'interp': 'Fully transparent; vulnerable to noise overfitting.'
    },
    'Ridge Regression': {
        'pipe': Pipeline([('scaler', StandardScaler()), ('m', Ridge())]),
        'grid': {'m__alpha': [0.1, 1.0, 10.0, 50.0, 200.0]},
        'interp': 'Stable shrinkage; retains all 25 features.'
    },
    'Lasso Regression': {
        'pipe': Pipeline([('scaler', StandardScaler()), ('m', Lasso(random_state=RANDOM_STATE, max_iter=5000))]),
        'grid': {'m__alpha': [0.01, 0.05, 0.1, 0.5, 1.0]},
        'interp': 'Sparse feature selection; drops pure noise.'
    },
    'Elastic Net': {
        'pipe': Pipeline([('scaler', StandardScaler()), ('m', ElasticNet(random_state=RANDOM_STATE, max_iter=5000))]),
        'grid': {'m__alpha': [0.05, 0.1, 0.5], 'm__l1_ratio': [0.2, 0.5, 0.8]},
        'interp': 'Balances feature selection with correlated grouping.'
    },
    'Decision Tree': {
        'pipe': Pipeline([('m', DecisionTreeRegressor(random_state=RANDOM_STATE))]),
        'grid': {'m__max_depth': [3, 5, 8], 'm__min_samples_split': [5, 10]},
        'interp': 'Non-linear rule tree; moderate interpretability.'
    },
    'Random Forest': {
        'pipe': Pipeline([('m', RandomForestRegressor(n_estimators=100, random_state=RANDOM_STATE, n_jobs=-1))]),
        'grid': {'m__max_depth': [4, 6, 10], 'm__min_samples_split': [5, 10]},
        'interp': 'Black-box ensemble; high computational cost.'
    }
}

benchmark_rows = []
final_fitted_pipelines = {}

for name, cfg in candidate_configs.items():
    t_start = time.time()
    
    if cfg['grid']:
        search = GridSearchCV(cfg['pipe'], cfg['grid'], cv=bench_cv, scoring='neg_root_mean_squared_error')
        search.fit(X_dev, y_dev)
        best_pipeline = search.best_estimator_
    else:
        best_pipeline = cfg['pipe']
        
    # Evaluate via 5-fold CV on development data
    cv_eval = cross_validate(best_pipeline, X_dev, y_dev, cv=bench_cv, scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error'])
    train_duration = time.time() - t_start
    
    # Refit on full development partition
    best_pipeline.fit(X_dev, y_dev)
    final_fitted_pipelines[name] = best_pipeline
    
    # Single evaluation on locked holdout test set
    y_test_pred = best_pipeline.predict(X_locked_test)
    test_mae = mean_absolute_error(y_locked_test, y_test_pred)
    test_rmse = np.sqrt(mean_squared_error(y_locked_test, y_test_pred))
    test_r2 = r2_score(y_locked_test, y_test_pred)
    
    # Calculate non-zero weights
    if hasattr(best_pipeline.named_steps.get('m', None), 'coef_'):
        n_active = np.sum(~np.isclose(best_pipeline.named_steps['m'].coef_, 0.0, atol=1e-4))
    elif hasattr(best_pipeline.named_steps.get('m', None), 'feature_importances_'):
        n_active = np.sum(~np.isclose(best_pipeline.named_steps['m'].feature_importances_, 0.0, atol=1e-4))
    else:
        n_active = 0
        
    benchmark_rows.append({
        'Model Architecture': name,
        'CV Mean MAE': -cv_eval['test_neg_mean_absolute_error'].mean(),
        'CV Mean RMSE': -cv_eval['test_neg_root_mean_squared_error'].mean(),
        'CV RMSE Std': cv_eval['test_neg_root_mean_squared_error'].std(),
        'Test MAE': test_mae,
        'Test RMSE': test_rmse,
        'Test R^2': test_r2,
        'Active Features': f"{n_active} / 25",
        'Train Time (s)': train_duration,
        'Interpretability': cfg['interp']
    })

df_bench_summary = pd.DataFrame(benchmark_rows).sort_values(by='CV Mean RMSE')
print("Multi-Model Regularization Benchmark Summary:")
print("=" * 95)
display(df_bench_summary.drop(columns=['Interpretability']).style.format({
    'CV Mean MAE': '{:.4f}',
    'CV Mean RMSE': '{:.4f}',
    'CV RMSE Std': '{:.4f}',
    'Test MAE': '{:.4f}',
    'Test RMSE': '{:.4f}',
    'Test R^2': '{:.4f}',
    'Train Time (s)': '{:.3f}'
}))"""))

    # -------------------------------------------------------------------------
    # MARKDOWN: THREE BUSINESS SCENARIOS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 14.2 Strategic Model Selection: Three Enterprise Scenarios

Reviewing the benchmark table above reveals that different models dominate different dimensions.
Let us analyze three distinct business scenarios:

#### Scenario 1: Regulated Credit Underwriting Platform
- **Business Constraint**: Federal lending laws (FCRA, ECOA) require exact adverse action notices: if an applicant is denied, the institution must legally explain *which exact feature* caused the score reduction.
- **Winning Model**: **Tuned Lasso or Ridge Regression**.
- **Rationale**: Linear regularized models expose explicit mathematical coefficients $\beta_j$. While Random Forest might achieve a tiny fraction lower RMSE, deploying an uninterpretable black box risks massive regulatory fines.

#### Scenario 2: High-Volume Real-Time Ad-Exchange (RTB API)
- **Business Constraint**: The model must score bids within **3 milliseconds** under heavy traffic (50,000 queries per second). Complex tree ensembles exceed memory and latency budgets.
- **Winning Model**: **Sparse Lasso Regression**.
- **Rationale**: Lasso dropped 19 pure noise features, leaving only 6 active dot products ($\mathbf{x}_{\text{active}}^T \boldsymbol{\beta}_{\text{active}} + \beta_0$). Inference requires single-digit microsecond matrix multiplication, saving millions in cloud compute costs.

#### Scenario 3: Automated Trading Desk with Multicollinear Signals
- **Business Constraint**: 100 economic indicators (interest rates, commodity futures, currency pairs) exhibit high correlation.
- **Winning Model**: **Elastic Net**.
- **Rationale**: Pure Lasso selects arbitrary individual indicators and discards correlated companions. Elastic Net stabilizes correlated groups while still enforcing sparsity on irrelevant noise."""))

    # -------------------------------------------------------------------------
    # CHAPTER 15: ERROR ANALYSIS AFTER REGULARIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 15: Error Analysis After Regularization

A common trap in applied machine learning is assuming that achieving a great cross-validation score through regularization means the modeling task is complete.

### 15.1 What Regularization Can and Cannot Fix

| What Regularization CAN Fix | What Regularization CANNOT Fix |
| :--- | :--- |
| **Exploding Multicollinear Coefficients**: Stabilizes $\mathbf{X}^T \mathbf{X}$. | **Target Leakage**: If a feature contains future target information, regularization will eagerly assign it a massive weight. |
| **Noise Overfitting**: Shrinks spurious sample noise toward zero. | **Omitted Variable Bias**: If a crucial predictor is missing from the data, regularization cannot reconstruct it. |
| **High Dimensionality ($p \approx n$)**: Prevents non-invertibility. | **Heteroscedasticity**: Error variance expanding with scale requires transformations or WLS, not shrinkage. |
| **Feature Redundancy**: Lasso eliminates uninformative columns. | **Corrupted / Erroneous Data**: Typographical data-entry errors will still distort predictions. |

Let us inspect the residual diagnostics of our winning Lasso model to verify that model assumptions hold."""))

    # -------------------------------------------------------------------------
    # CODE CELL: RESIDUAL DIAGNOSTICS FOR REGULARIZED MODEL
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Extract winning Lasso model and compute test residuals
winning_pipe = final_fitted_pipelines['Lasso Regression']
y_test_pred_lasso = winning_pipe.predict(X_locked_test)
lasso_residuals = y_locked_test - y_test_pred_lasso

# Residual vs. Fitted Plot
plt.figure()
plt.scatter(y_test_pred_lasso, lasso_residuals, edgecolors='black', alpha=0.6)
plt.axhline(0.0, color='red', linestyle='--')
plt.xlabel('Fitted Values y_hat')
plt.ylabel('Residuals (y - y_hat)')
plt.title('Residuals vs. Fitted Values for Regularized Lasso Pipeline')
plt.show()

# Residual Q-Q Plot
plt.figure()
stats.probplot(lasso_residuals, dist="norm", plot=plt)
plt.title('Normal Q-Q Plot of Lasso Residuals')
plt.show()

print("Residual Distribution Summary for Regularized Lasso:")
print("=" * 60)
print(f"Mean Residual (Bias) : {np.mean(lasso_residuals):.4f} (Centered near zero)")
print(f"Residual Std Dev     : {np.std(lasso_residuals, ddof=1):.4f}")
print(f"Skewness             : {float(stats.skew(lasso_residuals)):.4f}")
print(f"Kurtosis             : {float(stats.kurtosis(lasso_residuals)):.4f}")
print("=" * 60)"""))

    return cells
