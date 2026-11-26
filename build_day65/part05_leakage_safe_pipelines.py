"""
part05_leakage_safe_pipelines.py
Chapters 16, 17 & 18 for Week 10 Day 65:
- Chapter 16: Feature Selection Inside Pipelines
- Chapter 17: Cross-Validated Feature Selection
- Chapter 18: Feature-Selection Stability
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 16: FEATURE SELECTION INSIDE PIPELINES
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 16: Feature Selection Inside Pipelines

A frequent flaw in data science workflows is **Selection Leakage**: applying feature selection to the entire dataset before partitioning into cross-validation folds.

### 16.1 The Mechanics of Selection Leakage

Suppose a dataset contains $1,000$ pure random noise features and $N=100$ samples.
- By random chance alone, approximately $50$ noise features will have a sample correlation with $y$ exceeding $|r| > 0.20$.
- If an engineer runs `SelectKBest` on the entire dataset and selects the top 20 features, they select the 20 features that happened to align with the test targets by pure random noise.
- When cross-validation is evaluated on these pre-selected features, the validation folds report an artificially high $R^2 \approx 0.85$.
- When deployed on genuine unseen data, the model's performance collapses to $R^2 \le 0.0$.

> [!CAUTION]
> **The Golden Pipeline Rule**:
> Every step that learns from data—imputation medians, scaling means, categorical encodings, and **feature selection masks**—must be encapsulated inside a scikit-learn `Pipeline` or `ColumnTransformer`. The pipeline must fit strictly on the training partition of each fold!

Let us demonstrate the difference between unsafe full-dataset selection and a leak-proof pipeline."""))

    # -------------------------------------------------------------------------
    # CODE CELL: SELECTION LEAKAGE COMPARISON
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# 1. Deliberate Unsafe Selection Experiment on Pure Noise
rng_leak = np.random.default_rng(42)
n_samples_leak = 100
p_noise_features = 200

# 200 pure Gaussian noise features; target y is completely independent pure noise!
X_pure_noise = rng_leak.normal(0, 1, size=(n_samples_leak, p_noise_features))
y_pure_noise = rng_leak.normal(0, 1, size=n_samples_leak) # Zero true signal!

# UNSAFE WORKFLOW: Select top 10 features on the FULL dataset BEFORE cross-validation
selector_unsafe = SelectKBest(score_func=f_regression, k=10)
X_selected_unsafe = selector_unsafe.fit_transform(X_pure_noise, y_pure_noise)

# Cross-validate Linear Regression on pre-selected features
cv_leak = KFold(n_splits=5, shuffle=True, random_state=42)
unsafe_scores = cross_validate(LinearRegression(), X_selected_unsafe, y_pure_noise, cv=cv_leak, scoring='r2')
unsafe_mean_r2 = unsafe_scores['test_score'].mean()

# CORRECT LEAK-PROOF WORKFLOW: Encapsulate SelectKBest INSIDE the Pipeline
safe_leak_pipe = Pipeline([
    ('selector', SelectKBest(score_func=f_regression, k=10)),
    ('model', LinearRegression())
])
safe_scores = cross_validate(safe_leak_pipe, X_pure_noise, y_pure_noise, cv=cv_leak, scoring='r2')
safe_mean_r2 = safe_scores['test_score'].mean()

print("The Danger of Selection Leakage on Pure Noise Data (Zero True Signal):")
print("=" * 75)
print(f"Unsafe Selection (Pre-Filtered Full Data) Cross-Validated R^2 : {unsafe_mean_r2:+.4f} (DECEPTIVELY POSITIVE!)")
print(f"Correct Pipeline Selection (Filtered inside Folds) CV R^2      : {safe_mean_r2:+.4f} (CORRECT NEGATIVE SCORE!)")
print("=" * 75)
print("Conclusion: Unsafe selection creates an illusion of high predictive power out of thin air.")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 17: CROSS-VALIDATED FEATURE SELECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 17: Cross-Validated Feature Selection

We now build an empirical cross-validation experiment comparing five distinct feature strategies on our clean housing dataset:
1. **Strategy 1: Full Baseline (No Selection)**: All engineered features.
2. **Strategy 2: Filter-Selected Pipeline**: `SelectKBest(score_func=f_regression, k=8)`.
3. **Strategy 3: Wrapper-Selected Pipeline**: `RFE(estimator=Ridge(), n_features_to_select=8)`.
4. **Strategy 4: Embedded-Selected Pipeline**: `SelectFromModel(estimator=Lasso(alpha=200))`.
5. **Strategy 5: Pure Regularization (No Explicit Selection)**: Ridge regression ($\alpha = 50.0$) retaining all features with $L_2$ shrinkage.

We evaluate each strategy across 5 identical folds on our development partition."""))

    # -------------------------------------------------------------------------
    # CODE CELL: 5-WAY STRATEGY BENCHMARK
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Build end-to-end composite transformers
composite_prep = Pipeline([
    ('num_eng', NumericalFeatureEngineer()),
    ('cat_map', CustomCategoricalMapper(mapping=condition_mapping)),
    ('date_eng', DateTimeFeatureEngineer(date_column='sale_date'))
])

# Transform X_train_clean to get complete engineered DataFrame
X_tr_eng = composite_prep.fit_transform(X_train_clean)
X_te_eng = composite_prep.transform(X_test_clean)

# Define column groups
num_cols_all = X_tr_eng.select_dtypes(include=[np.number]).columns.tolist()
cat_cols_all = X_tr_eng.select_dtypes(include=['object']).columns.tolist()

col_transformer = ColumnTransformer(transformers=[
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scaler', StandardScaler())]), num_cols_all),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('ohe', OneHotEncoder(drop='first', handle_unknown='ignore'))]), cat_cols_all)
])

# Define 5 benchmark strategies
bench_cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

strategies = {
    '1. Full Baseline (No Selection)': Pipeline([
        ('prep', col_transformer),
        ('model', LinearRegression())
    ]),
    '2. Filter Selection (SelectKBest k=12)': Pipeline([
        ('prep', col_transformer),
        ('selector', SelectKBest(score_func=f_regression, k=12)),
        ('model', LinearRegression())
    ]),
    '3. Wrapper Selection (RFE n=12)': Pipeline([
        ('prep', col_transformer),
        ('selector', RFE(estimator=Ridge(alpha=10.0), n_features_to_select=12)),
        ('model', LinearRegression())
    ]),
    '4. Embedded Selection (Lasso SelectFromModel)': Pipeline([
        ('prep', col_transformer),
        ('selector', SelectFromModel(estimator=Lasso(alpha=250.0, random_state=RANDOM_STATE, max_iter=5000), threshold='mean')),
        ('model', LinearRegression())
    ]),
    '5. Pure Regularization (Ridge alpha=50)': Pipeline([
        ('prep', col_transformer),
        ('model', Ridge(alpha=50.0))
    ])
}

strategy_results = []

print("Running 5-Way Feature Engineering & Selection Benchmark...")
print("=" * 80)

for name, pipe in strategies.items():
    t0 = time.time()
    cv_res = cross_validate(
        pipe, X_tr_eng, y_train_raw, cv=bench_cv,
        scoring=['neg_root_mean_squared_error', 'neg_mean_absolute_error'],
        n_jobs=-1
    )
    duration = time.time() - t0
    
    # Fit on full training data to count selected features
    pipe.fit(X_tr_eng, y_train_raw)
    if 'selector' in pipe.named_steps:
        n_sel = int(np.sum(pipe.named_steps['selector'].get_support()))
    else:
        n_sel = pipe.named_steps['prep'].transform(X_tr_eng).shape[1]
        
    strategy_results.append({
        'Strategy': name,
        'CV Mean MAE ($)': -cv_res['test_neg_mean_absolute_error'].mean(),
        'CV Mean RMSE ($)': -cv_res['test_neg_root_mean_squared_error'].mean(),
        'CV RMSE Std ($)': cv_res['test_neg_root_mean_squared_error'].std(),
        'Features Selected': n_sel,
        'Fit Time (s)': duration
    })
    print(f"Finished {name:<45} | CV RMSE: ${-cv_res['test_neg_root_mean_squared_error'].mean():,.2f}")

df_strategy_summary = pd.DataFrame(strategy_results).sort_values(by='CV Mean RMSE ($)')
print("=" * 80)
display(df_strategy_summary.style.format({
    'CV Mean MAE ($)': '${:,.2f}',
    'CV Mean RMSE ($)': '${:,.2f}',
    'CV RMSE Std ($)': '{:,.2f}',
    'Fit Time (s)': '{:.2f}'
}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 18: FEATURE-SELECTION STABILITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 18: Feature-Selection Stability

In textbooks, feature selection is often depicted as a deterministic discovery of "the true variables". In production, **feature selection is a stochastic process subject to sampling variance**.

### 18.1 Why Do Selected Features Change Across Resamples?

When two or more features are collinear (e.g., `living_area` and `sqft_tax_proxy`):
- In bootstrap sample 1, `living_area` happens to correlate slightly higher ($r = 0.884$) than `sqft_tax_proxy` ($r = 0.881$). Lasso selects `living_area` and drops `sqft_tax_proxy`.
- In bootstrap sample 2, a slight perturbation reverses the sample correlation. Lasso selects `sqft_tax_proxy` and drops `living_area`.

To stakeholders, this looks like the model is unstable or untrustworthy.

### 18.2 Stability Selection

**Stability Selection** (Meinshausen and Bühlmann, 2010) addresses this by running feature selection across $B = 50$ bootstrap sub-samples and computing the **Selection Probability** for each feature:
$$\Pi_j = \frac{1}{B} \sum_{b=1}^B \mathbb{I}(j \in \hat{S}_b)$$
Features with selection probability $\Pi_j \ge \pi_{\text{threshold}}$ (e.g., $75\%$) form the stable, robust core predictor set.

Let us measure the selection stability of Lasso vs. Filter selection across 30 bootstrap resamples."""))

    # -------------------------------------------------------------------------
    # CODE CELL: STABILITY SELECTION SIMULATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Preprocess training features for stability simulation
X_tr_proc = col_transformer.fit_transform(X_tr_eng)
all_feat_names = col_transformer.get_feature_names_out()

n_bootstraps = 30
subsample_size = int(0.75 * len(X_tr_proc))

lasso_stability_counts = np.zeros(len(all_feat_names))
filter_stability_counts = np.zeros(len(all_feat_names))

for b in range(n_bootstraps):
    boot_rng = np.random.default_rng(3000 + b)
    boot_idx = boot_rng.choice(len(X_tr_proc), size=subsample_size, replace=True)
    X_b = X_tr_proc[boot_idx]
    y_b = y_train_raw[boot_idx]
    
    # 1. Lasso Selection (alpha = 300)
    lasso_b = Lasso(alpha=300.0, random_state=42, max_iter=5000).fit(X_b, y_b)
    lasso_stability_counts += (~np.isclose(lasso_b.coef_, 0.0, atol=1e-3)).astype(int)
    
    # 2. Filter Selection (Top 8 features by F-score)
    f_b, _ = f_regression(X_b, y_b)
    top_8_idx = np.argsort(f_b)[::-1][:8]
    filter_stability_counts[top_8_idx] += 1

df_stability = pd.DataFrame({
    'Feature Name': all_feat_names,
    'Lasso Selection Frequency (%)': (lasso_stability_counts / n_bootstraps) * 100.0,
    'Filter Selection Frequency (%)': (filter_stability_counts / n_bootstraps) * 100.0
}).sort_values(by='Lasso Selection Frequency (%)', ascending=False).reset_index(drop=True)

print("Feature Selection Stability Audit Across 30 Bootstrap Resamples:")
print("=" * 80)
display(df_stability.head(12).style.format({
    'Lasso Selection Frequency (%)': '{:.1f}%',
    'Filter Selection Frequency (%)': '{:.1f}%'
}))"""))

    return cells
