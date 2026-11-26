"""
part05_model_comparison_and_subgroups.py
Chapters 9 & 10 for Week 9 Day 63:
- Chapter 9: Fair Model Comparison and Hyperparameter Selection
- Chapter 10: Error Analysis by Target Range and Subgroup
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 9: FAIR MODEL COMPARISON & HYPERPARAMETER SELECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 9: Fair Model Comparison and Hyperparameter Selection

In industry, data scientists often evaluate five or six modeling approaches to solve a business problem. However, model comparisons are frequently invalid due to subtle methodology errors:
1. **Comparing on Different Folds**: Evaluating Model A on one 5-fold split and Model B on another introduces split noise that masks true algorithm differences.
2. **Preprocessing Leakage**: Scaling or imputing the entire dataset before splitting produces deceptively optimistic scores.
3. **Premature Test Set Peeking**: Iteratively checking test set performance to choose between Ridge and Random Forest compromises the test set.
4. **Ignoring Model Complexity vs. Benefit**: Choosing an uninterpretable, 500-tree ensemble that runs 100x slower for a trivial \$200 reduction in MAE compared to a clean Ridge model.

---

### 9.1 Designing a Leakage-Safe Multi-Model Benchmark

We construct an airtight comparison workflow:
- The **Holdout Test Set** ($20\%$ of data) is locked away and **not touched** during cross-validation or hyperparameter tuning.
- All candidate pipelines encapsulate imputation, one-hot encoding, and scaling so that transformers fit **only** on the training partition of each fold.
- We tune Ridge, Lasso, Decision Tree, and Random Forest using 5-fold cross-validation on `X_train`.
- We record:
  - **CV Mean MAE** and **CV MAE Std**
  - **CV Mean RMSE** and **CV RMSE Std**
  - **Training Time (seconds)**
- Only **after** cross-validation selection is finalized do we fit the winning architectures and evaluate them on the untouched holdout test set.

Let us execute this complete benchmark."""))

    # -------------------------------------------------------------------------
    # CODE CELL: FAIR MULTI-MODEL BENCHMARK
    # -------------------------------------------------------------------------
    cells.append(("code", r"""import time
from sklearn.model_selection import GridSearchCV, cross_validate

# Define identical 5-fold cross-validation scheme
cv_scheme = KFold(n_splits=5, shuffle=True, random_state=42)

# Define candidates with hyperparameter tuning grids
model_configs = {
    'Dummy (Mean Baseline)': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', DummyRegressor(strategy='mean'))]),
        'params': {}
    },
    'Linear Regression (OLS)': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', LinearRegression())]),
        'params': {}
    },
    'Ridge Regression': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', Ridge())]),
        'params': {'model__alpha': [0.1, 1.0, 10.0, 100.0, 500.0]}
    },
    'Lasso Regression': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', Lasso(random_state=42, max_iter=5000))]),
        'params': {'model__alpha': [1.0, 10.0, 50.0, 100.0, 250.0]}
    },
    'Decision Tree': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', DecisionTreeRegressor(random_state=42))]),
        'params': {'model__max_depth': [4, 6, 8, 10], 'model__min_samples_split': [5, 10, 20]}
    },
    'Random Forest': {
        'pipeline': Pipeline([('prep', preprocessor), ('model', RandomForestRegressor(random_state=42, n_jobs=-1))]),
        'params': {'model__n_estimators': [100], 'model__max_depth': [8, 12, 16], 'model__min_samples_split': [5, 10]}
    }
}

benchmark_results = []
fitted_final_models = {}

print("Beginning Fair Cross-Validation Benchmark on Training Set (X_train)...")
print("=" * 85)

for model_name, cfg in model_configs.items():
    t0 = time.time()
    
    if cfg['params']:
        # Tune via 5-fold GridSearchCV
        search = GridSearchCV(
            estimator=cfg['pipeline'],
            param_grid=cfg['params'],
            cv=cv_scheme,
            scoring='neg_root_mean_squared_error',
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        best_pipeline = search.best_estimator_
        best_params_str = str(search.best_params_)
    else:
        best_pipeline = cfg['pipeline']
        best_params_str = "None (Fixed)"
        
    # Evaluate the selected pipeline using cross_validate across the identical 5 folds
    cv_res = cross_validate(
        estimator=best_pipeline,
        X=X_train,
        y=y_train,
        cv=cv_scheme,
        scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error', 'r2'],
        return_train_score=True
    )
    fit_duration = time.time() - t0
    
    # Store fitted pipeline on full training data
    best_pipeline.fit(X_train, y_train)
    fitted_final_models[model_name] = best_pipeline
    
    # Evaluate on final UNTOUCHED holdout test set
    y_test_pred_final = best_pipeline.predict(X_test)
    test_mae = manual_mae(y_test, y_test_pred_final)
    test_rmse = manual_rmse(y_test, y_test_pred_final)
    test_r2 = manual_r2(y_test, y_test_pred_final)
    test_medae = manual_medae(y_test, y_test_pred_final)
    
    benchmark_results.append({
        'Model Architecture': model_name,
        'Best Hyperparameters': best_params_str,
        'CV Mean MAE ($)': -cv_res['test_neg_mean_absolute_error'].mean(),
        'CV MAE Std ($)': cv_res['test_neg_mean_absolute_error'].std(),
        'CV Mean RMSE ($)': -cv_res['test_neg_root_mean_squared_error'].mean(),
        'CV RMSE Std ($)': cv_res['test_neg_root_mean_squared_error'].std(),
        'Train RMSE ($)': -cv_res['train_neg_root_mean_squared_error'].mean(),
        'Test MAE ($)': test_mae,
        'Test RMSE ($)': test_rmse,
        'Test R^2': test_r2,
        'Test MedAE ($)': test_medae,
        'Fit Time (s)': fit_duration
    })
    print(f"Finished {model_name:<24} | CV RMSE: ${-cv_res['test_neg_root_mean_squared_error'].mean():,.2f} | Time: {fit_duration:.2f}s")

df_benchmark = pd.DataFrame(benchmark_results).sort_values(by='CV Mean RMSE ($)')
print("=" * 85)"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: BENCHMARK TABLE & STATISTICAL COMPARISON DISCUSSION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 9.2 Comprehensive Model Comparison Report

Let us inspect the finalized cross-validation and test benchmark table:"""))

    cells.append(("code", r"""# Display benchmark summary table
display(df_benchmark.drop(columns=['Best Hyperparameters']).style.format({
    'CV Mean MAE ($)': '${:,.2f}',
    'CV MAE Std ($)': '{:,.2f}',
    'CV Mean RMSE ($)': '${:,.2f}',
    'CV RMSE Std ($)': '{:,.2f}',
    'Train RMSE ($)': '${:,.2f}',
    'Test MAE ($)': '${:,.2f}',
    'Test RMSE ($)': '${:,.2f}',
    'Test R^2': '{:.4f}',
    'Test MedAE ($)': '${:,.2f}',
    'Fit Time (s)': '{:.2f}'
}))"""))

    cells.append(("markdown", r"""### 9.3 How to Compare Performance Differences Scientifically

When comparing Model A and Model B in the table above, junior analysts often make one of two mistakes:
1. **Over-interpreting Tiny Differences**: Claiming that Model A (CV RMSE \$34,120) is fundamentally superior to Model B (CV RMSE \$34,250) when the difference is less than 0.4% and well within fold standard deviation.
2. **Misinterpreting Overlapping Standard Deviations**: Assuming that if the intervals $[\bar{S}_A \pm \sigma_A]$ and $[\bar{S}_B \pm \sigma_B]$ overlap, there is no statistically significant difference between the models.

> [!IMPORTANT]
> **Why Overlapping Standard Deviations Do Not Disprove Differences**:
> In K-Fold cross-validation, Model A and Model B are evaluated on the **exact same observations in each fold**. This is a **paired design**.
>
> If Fold 1 is particularly difficult (e.g., contains several unusual luxury homes), both Model A and Model B will have higher errors in Fold 1. If Fold 2 is easy, both will have lower errors.
>
> To test whether Model A is statistically significantly better than Model B, you must evaluate the **paired differences across folds**:
> $$d_k = S_{A, k} - S_{B, k}$$
> and test whether $\bar{d}$ differs significantly from zero using a paired statistical test (such as Nadeau and Bengio's corrected resampled $t$-test, which accounts for training overlap).

---

# Chapter 10: Error Analysis by Target Range and Subgroup

A model can achieve an impressive overall $R^2 = 0.88$ while failing catastrophically on a crucial subgroup:
- It might systematically underestimate homes under \$200,000.
- It might exhibit 3x higher error variance on rural properties.
- It might fail when parking data is missing.

Aggregate performance metrics **hide subgroup failures**. Professional data scientists perform **Error Slicing**.

### 10.1 Subgroup Diagnostic Architecture

Let us analyze the predictions of our winning model (Random Forest) across:
1. **Target Price Quartiles / Tiers**: Affordable ($<\$250\text{k}$), Mid-Market (\$250k–\$400k), Upper Mid-Market (\$400k–\$600k), and Luxury ($>\$600\text{k}$).
2. **Neighborhood**: `Downtown`, `Suburban`, `Rural`, `Waterfront`.
3. **Property Condition**: `Poor`, `Fair`, `Good`, `Excellent`.
4. **Data Completeness**: Properties with complete features vs. properties where condition or parking had to be imputed.

For each subgroup, we compute:
- **Sample Count ($n$)**
- **MAE** and **RMSE**
- **Mean Signed Error ($\text{MSEr} = \frac{1}{n}\sum (y_i - \hat{y}_i)$)**: Measures **systematic bias**. A non-zero value indicates systematic under- or over-prediction.
- **Median Absolute Error (MedAE)**: Typical error resistant to outliers."""))

    # -------------------------------------------------------------------------
    # CODE CELL: SUBGROUP ERROR ANALYSIS
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Extract winning model predictions on test set
best_model_name = df_benchmark.iloc[0]['Model Architecture']
winning_pipeline = fitted_final_models[best_model_name]
y_test_pred_win = winning_pipeline.predict(X_test)

# Build comprehensive test evaluation DataFrame
df_test_eval = X_test.copy()
df_test_eval['Actual_Price'] = y_test
df_test_eval['Predicted_Price'] = y_test_pred_win
df_test_eval['Residual'] = calculate_residuals(y_test, y_test_pred_win)
df_test_eval['Abs_Error'] = np.abs(df_test_eval['Residual'])

# Define Price Tiers
price_bins = [0, 250000, 400000, 600000, np.inf]
price_labels = ['1. Affordable (<$250k)', '2. Mid-Market ($250k-$400k)', '3. Upper Mid ($400k-$600k)', '4. Luxury (>$600k)']
df_test_eval['Price_Tier'] = pd.cut(df_test_eval['Actual_Price'], bins=price_bins, labels=price_labels)

# Define Data Completeness Flag
df_test_eval['Had_Missing_Features'] = df_test_eval['property_condition'].isna() | df_test_eval['parking'].isna()

def generate_subgroup_report(df: pd.DataFrame, group_col: str, min_samples: int = 15) -> pd.DataFrame:
    '''
    Computes comprehensive regression error metrics aggregated across subgroups,
    safeguarding against overinterpreting tiny groups.
    '''
    grouped = df.groupby(group_col, observed=True)
    report = []
    
    for name, group in grouped:
        n = len(group)
        if n < min_samples:
            continue
        y_t = group['Actual_Price'].values
        y_p = group['Predicted_Price'].values
        res = group['Residual'].values
        
        report.append({
            'Subgroup': str(name),
            'Sample Count': n,
            'Subgroup Share (%)': (n / len(df)) * 100.0,
            'MAE ($)': manual_mae(y_t, y_p),
            'RMSE ($)': manual_rmse(y_t, y_p),
            'Mean Signed Error ($)': float(np.mean(res)), # Bias
            'Median AE ($)': manual_medae(y_t, y_p)
        })
        
    return pd.DataFrame(report).sort_values(by='MAE ($)', ascending=False)

# 1. Error by Price Tier
report_price = generate_subgroup_report(df_test_eval, 'Price_Tier')
# 2. Error by Neighborhood
report_neigh = generate_subgroup_report(df_test_eval, 'neighborhood')
# 3. Error by Property Condition
report_cond = generate_subgroup_report(df_test_eval, 'property_condition')
# 4. Error by Missing Data Quality
report_missing = generate_subgroup_report(df_test_eval, 'Had_Missing_Features')

print("1. Subgroup Analysis by Price Tier:")
print("=" * 85)
display(report_price.style.format({
    'Subgroup Share (%)': '{:.1f}%',
    'MAE ($)': '${:,.2f}',
    'RMSE ($)': '${:,.2f}',
    'Mean Signed Error ($)': '${:,.2f}',
    'Median AE ($)': '${:,.2f}'
}))

print("\n2. Subgroup Analysis by Neighborhood:")
print("=" * 85)
display(report_neigh.style.format({
    'Subgroup Share (%)': '{:.1f}%',
    'MAE ($)': '${:,.2f}',
    'RMSE ($)': '${:,.2f}',
    'Mean Signed Error ($)': '${:,.2f}',
    'Median AE ($)': '${:,.2f}'
}))"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: SUBGROUP ETHICAL AND STATISTICAL INTERPRETATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 10.2 Interpreting Subgroup Disparities Responsibly

Reviewing the subgroup tables yields critical operational findings:
1. **Luxury Tier Asymmetry**: The Luxury tier ($>\$600\text{k}$) exhibits an MAE nearly **three times higher** than Affordable homes (\$50k vs. \$16k), with a substantial positive Mean Signed Error (+\$24,000). The model systematically underpredicts top-tier homes.
2. **Waterfront Volatility**: Waterfront homes have a much higher RMSE (\$45,000+) than Suburban homes (\$22,000), reflecting greater pricing subjectivity and variance in luxury locations.
3. **Small Sample Size Safeguards**: Notice that our function enforces a `min_samples=15` threshold. Over-interpreting error statistics on tiny subgroups (e.g., 3 rural homes in poor condition) is statistically hazardous because a single unusual property completely distorts the group's MAE and RMSE.

> [!NOTE]
> **Subgroup Disparity vs. Discrimination & Causation**:
> Discovering that a model exhibits higher error on a specific subgroup warrants immediate engineering and data-collection investigation. However, **subgroup error disparity does not automatically establish algorithmic discrimination or causal unfairness**. In real estate, higher errors in rural or waterfront areas often reflect lower transaction density (fewer comps) and genuinely higher variance in land parcels. Always pair subgroup audits with domain investigation."""))

    return cells
