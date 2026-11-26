"""
part04_feature_selection_methods.py
Chapters 12, 13, 14 & 15 for Week 10 Day 65:
- Chapter 12: Filter Methods
- Chapter 13: Wrapper Methods
- Chapter 14: Embedded Feature Selection
- Chapter 15: Comparing Filter, Wrapper, and Embedded Methods
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 12: FILTER METHODS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 12: Filter Methods

**Filter Methods** select features based solely on their statistical characteristics (variance, correlation, mutual information) **before fitting the final predictive model**.

```
All Candidate Features ---> [ Statistical Filter (Variance / F-Test / Mutual Info) ] ---> Top K Features ---> [ Estimator ]
```

### 12.1 Core Filter Techniques

1. **Variance Thresholding (`VarianceThreshold`)**:
   - Removes features whose sample variance $\text{Var}(X) \le \tau$.
   - A near-constant feature (e.g., $99.9\%$ of values are identical) contains virtually zero predictive entropy and adds unnecessary column overhead.
2. **Univariate Linear Correlation (`f_regression`)**:
   - Computes Pearson correlation $r(x_j, y)$ and tests the null hypothesis of zero linear relationship via an $F$-statistic.
   - *Limitation*: Captures only linear relationships; blind to parabolic or non-linear dependencies.
3. **Mutual Information (`mutual_info_regression`)**:
   - Non-parametric metric measuring the reduction in uncertainty of $Y$ given knowledge of $X$:
     $$I(X; Y) = \iint p(x, y) \ln\left( \frac{p(x, y)}{p(x) p(y)} \right) dx dy$$
   - Captures **any arbitrary non-linear, trigonometric, or clustering relationship**.

#### The Fundamental Blind Spot of Filter Methods:
Filter methods evaluate features **in isolation (univariately)**.
- A feature that has zero marginal correlation with $y$ can be **massively predictive when paired with another feature** (e.g., XOR logic, or multiplicative interactions like `living_area * neighborhood`).
- Univariate filters will mistakenly drop these interaction components!

Let us implement and compare univariate $F$-score and Mutual Information on our engineered dataset."""))

    # -------------------------------------------------------------------------
    # CODE CELL: FILTER METHODS IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Prepare numeric feature matrix for filter evaluation
filter_cols = [
    'living_area', 'bedrooms', 'bathrooms', 'property_age', 'distance_to_center',
    'baths_per_bed', 'area_per_room', 'property_age_squared', 'log_distance_to_center',
    'noise_lottery_draw', 'noise_ambient_decibels'
]

X_filter_train = df_train_temporal[filter_cols].values
y_filter_train = y_train_raw

# 1. Variance Thresholding (Check for near-constant features)
vt = VarianceThreshold(threshold=0.01)
vt.fit(X_filter_train)
print(f"Variance Threshold: Retained {np.sum(vt.get_support())} / {len(filter_cols)} features.")

# 2. F-Regression (Linear Correlation F-statistic)
f_scores, f_pvalues = f_regression(X_filter_train, y_filter_train)

# 3. Mutual Information (Non-linear Dependency)
mi_scores = mutual_info_regression(X_filter_train, y_filter_train, random_state=RANDOM_STATE)

df_filter_rankings = pd.DataFrame({
    'Feature': filter_cols,
    'F-Statistic': f_scores,
    'F-Test p-value': f_pvalues,
    'Mutual Information (nats)': mi_scores
}).sort_values(by='Mutual Information (nats)', ascending=False).reset_index(drop=True)

print("\nFilter Method Feature Rankings (F-Score vs. Mutual Information):")
print("=" * 80)
display(df_filter_rankings.style.format({
    'F-Statistic': '{:,.1f}',
    'F-Test p-value': '{:.2e}',
    'Mutual Information (nats)': '{:.4f}'
}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 13: WRAPPER METHODS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 13: Wrapper Methods

Unlike filter methods that evaluate features univariately, **Wrapper Methods** use an actual machine learning estimator to evaluate combinations of features, treating feature selection as a **search problem**.

```
Candidate Feature Subset ---> [ Train Model ] ---> [ Evaluate Out-of-Sample Score ] ---> Update Subset
```

### 13.1 Recursive Feature Elimination (RFE) and Sequential Selection

1. **Recursive Feature Elimination (RFE)**:
   - Fits the estimator on the full feature set.
   - Evaluates feature weights ($|\beta_j|$ in linear models, or `feature_importances_` in trees).
   - Prunes the least important feature(s) and refits the model iteratively until $K$ features remain.
   - **RFECV**: Integrates cross-validation to automatically determine the optimal number of features.
2. **Sequential Feature Selection (SFS)**:
   - **Forward Selection**: Starts with 0 features; iteratively adds the single feature that produces the greatest cross-validated score improvement.
   - **Backward Selection**: Starts with all features; iteratively removes the feature whose removal degrades cross-validation score the least.

#### Trade-offs of Wrapper Methods:
- **Strengths**: Captures interactions and collinear dependencies directly tailored to the chosen estimator.
- **Weaknesses**: Computationally expensive ($O(p^2)$ model fits); prone to overfitting if not validated within nested cross-validation loops.

Let us execute `RFE` and `RFECV` using a Ridge regression backbone."""))

    # -------------------------------------------------------------------------
    # CODE CELL: RFE IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Standardize features for RFE with Ridge
scaler_rfe = StandardScaler()
X_rfe_scaled = scaler_rfe.fit_transform(X_filter_train)

# Run Recursive Feature Elimination with Cross-Validation (RFECV)
rfecv_estimator = Ridge(alpha=10.0)
rfecv = RFECV(
    estimator=rfecv_estimator,
    step=1,
    cv=KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
    scoring='neg_root_mean_squared_error',
    min_features_to_select=3
)
rfecv.fit(X_rfe_scaled, y_filter_train)

# Extract RFE Rankings
df_rfe_results = pd.DataFrame({
    'Feature': filter_cols,
    'Selected?': rfecv.support_,
    'RFE Rank': rfecv.ranking_
}).sort_values(by='RFE Rank').reset_index(drop=True)

print("Recursive Feature Elimination (RFECV) Results:")
print("=" * 65)
print(f"Optimal Number of Features Selected by RFECV: {rfecv.n_features_} / {len(filter_cols)}")
display(df_rfe_results)

# Plot RFECV Performance vs. Number of Features
plt.figure()
cv_scores = -rfecv.cv_results_['mean_test_score']
plt.plot(np.arange(rfecv.min_features_to_select, len(filter_cols) + 1), cv_scores, 'o-', linewidth=2)
plt.xlabel('Number of Features Selected')
plt.ylabel('CV Root Mean Squared Error ($)')
plt.title('RFECV: Out-of-Fold Validation Error vs. Feature Count')
plt.show()"""))

    # -------------------------------------------------------------------------
    # CHAPTER 14: EMBEDDED FEATURE SELECTION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 14: Embedded Feature Selection

**Embedded Methods** perform feature selection natively **during the optimization process of model fitting**. They combine the computational efficiency of filter methods with the interaction awareness of wrapper methods.

### 14.1 Embedded Mechanisms

1. **Lasso ($L_1$) and Elastic Net Regularization**:
   - The non-differentiable $L_1$ penalty drives uninformative or redundant weights to identically zero during coordinate descent.
2. **Tree-Based Feature Importance (Mean Decrease in Impurity - MDI)**:
   - Measures total variance reduction brought by splits on feature $x_j$.
   - *Severe Bias Trap*: MDI heavily favors continuous, high-cardinality features over discrete binary indicators.
3. **Permutation Feature Importance**:
   - Evaluated on **held-out validation data**. Permutes the values of feature $x_j$ at inference time, breaking its relationship with $y$, and records the increase in prediction error:
     $$\Delta \text{Error}_j = \text{Error}(\mathbf{X}_{\text{perm } j}, \mathbf{y}) - \text{Error}(\mathbf{X}, \mathbf{y})$$
   - Model-agnostic and free from tree cardinality bias.

Let us implement embedded selection via `SelectFromModel` with Lasso and contrast it with Permutation Importance."""))

    # -------------------------------------------------------------------------
    # CODE CELL: EMBEDDED SELECTION VIA SELECTFROMMODEL
    # -------------------------------------------------------------------------
    cells.append(("code", r"""from sklearn.inspection import permutation_importance

# 1. Embedded Selection via SelectFromModel with Lasso
lasso_selector = Lasso(alpha=250.0, random_state=RANDOM_STATE, max_iter=5000)
embed_selector = SelectFromModel(estimator=lasso_selector, threshold='mean')
embed_selector.fit(X_rfe_scaled, y_filter_train)

# 2. Fit Random Forest and Compute Permutation Importance on held-out validation fold
rf_embed = RandomForestRegressor(n_estimators=100, max_depth=8, random_state=RANDOM_STATE, n_jobs=-1)
rf_embed.fit(X_rfe_scaled, y_filter_train)

# Split a 20% validation split from training data for permutation testing
X_sub_tr, X_sub_va, y_sub_tr, y_sub_va = train_test_split(X_rfe_scaled, y_filter_train, test_size=0.20, random_state=42)
rf_embed.fit(X_sub_tr, y_sub_tr)
perm_res = permutation_importance(rf_embed, X_sub_va, y_sub_va, n_repeats=10, random_state=RANDOM_STATE)

df_embedded_rankings = pd.DataFrame({
    'Feature': filter_cols,
    'Lasso Coef ($)': embed_selector.estimator_.coef_,
    'SelectFromModel Keep?': embed_selector.get_support(),
    'Permutation Importance (RMSE Increase)': perm_res.importances_mean
}).sort_values(by='Permutation Importance (RMSE Increase)', ascending=False).reset_index(drop=True)

print("Embedded Selection & Permutation Importance Summary:")
print("=" * 85)
display(df_embedded_rankings.style.format({
    'Lasso Coef ($)': '${:,.2f}',
    'Permutation Importance (RMSE Increase)': '{:,.2f}'
}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 15: COMPARING FILTER, WRAPPER, AND EMBEDDED METHODS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 15: Comparing Filter, Wrapper, and Embedded Methods

Selecting an appropriate feature selection methodology depends strictly on dataset dimensionality, computational budget, and interaction complexity:

### 15.1 Architectural Comparison Matrix

| Dimension | Filter Methods | Wrapper Methods | Embedded Methods |
| :--- | :--- | :--- | :--- |
| **Typical Algorithms** | VarianceThreshold, $F$-test, Mutual Info | RFE, RFECV, Forward/Backward SFS | Lasso, Elastic Net, `SelectFromModel` |
| **Computational Cost** | **Extremely Low** ($O(p)$ univariate passes) | **High to Extreme** ($O(p^2)$ refits) | **Moderate** (Built into single fit) |
| **Interaction Awareness** | **Zero** (Evaluates features in isolation) | **High** (Evaluates joint subsets) | **Moderate to High** (Regularizer / Trees) |
| **Estimator Dependence** | **Model-Agnostic** (Pure statistics) | **Estimator-Dependent** | **Estimator-Specific** |
| **Overfitting Risk** | Zero (if computed on train) | High (can overfit selection) | Low to Moderate (regularized) |
| **Recommended Use Case** | Initial screening on $p > 1,000$ columns | Final tuning on small subsets ($p < 30$) | Standard production linear / tree pipelines |

In the next part, we assemble these tools into **leakage-safe pipelines**."""))

    return cells
