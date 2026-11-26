"""
part04_practical_regularization.py
Chapters 9, 10 & 11 for Week 10 Day 64:
- Chapter 9: Why Feature Scaling Matters
- Chapter 10: Polynomial Regression with Regularization
- Chapter 11: Regularization Strength and Coefficient Paths
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 9: WHY FEATURE SCALING MATTERS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 9: Why Feature Scaling Matters

In unregularized Ordinary Least Squares, feature scaling is mathematically invariant for point predictions: multiplying a feature by $1,000$ simply divides its OLS coefficient by $1,000$, leaving the fitted value $\hat{y}$ unchanged.

In **regularized regression (Ridge, Lasso, Elastic Net)**, feature scaling is **strictly mandatory**.

### 9.1 The Mathematical Distortion of Unscaled Penalties

Consider two housing features with drastically different physical units:
1. $x_1$: Living area in **Square Feet** (values range from $1,000$ to $4,000$).
   - A \$100/sq ft value corresponds to an unscaled coefficient of $\beta_1 = 100$.
2. $x_2$: Distance to city center in **Kilometers** (values range from $1.0$ to $25.0$).
   - A \$5,000/km discount corresponds to an unscaled coefficient of $\beta_2 = -5000$.

Now inspect their contributions to the Ridge penalty $\sum \beta_j^2$:
$$\text{Penalty Contribution}(x_1) = (100)^2 = 10,000$$
$$\text{Penalty Contribution}(x_2) = (-5000)^2 = 25,000,000$$

The penalty for distance is **2,500 times larger** simply because of the chosen unit of measurement (kilometers instead of meters or millimeters)!
- The optimization algorithm will aggressively shrink $\beta_2$ to avoid the massive penalty, regardless of how important distance actually is.
- If distance were measured in millimeters, its values would be in the millions, its coefficient would be $0.005$, and its penalty contribution would be $0.000025$, rendering it completely immune to regularization.

> [!IMPORTANT]
> **The Standardization Rule**:
> Features must be transformed to a uniform scale (mean $\mu = 0$, standard deviation $\sigma = 1$) so that every coefficient $\beta_j$ represents the change in $y$ associated with a **one-standard-deviation change in $x_j$**.
>
> **Leakage Prevention**: The scaler must be fitted **exclusively on the training partition**:
> ```python
> pipeline = Pipeline([
>     ('scaler', StandardScaler()),
>     ('model', Ridge(alpha=10.0))
> ])
> ```

Let us demonstrate the dramatic performance divergence of regularized models with and without scaling."""))

    # -------------------------------------------------------------------------
    # CODE CELL: SCALING EXPERIMENT
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate features with wildly disparate units
rng_scale = np.random.default_rng(42)
n_sc = 300

# Feature 1: Living area in sq ft (1000 - 4500)
sqft_raw = rng_scale.uniform(1000, 4500, size=n_sc)
# Feature 2: Age in years (0 - 80)
age_raw = rng_scale.uniform(0, 80, size=n_sc)
# Feature 3: Distance in km (0.5 - 35)
dist_raw = rng_scale.uniform(0.5, 35, size=n_sc)
# Feature 4: Lot size in acres (0.1 - 5.0)
lot_raw = rng_scale.uniform(0.1, 5.0, size=n_sc)

# True price relationship
price_raw = (
    150000.0 
    + 140.0 * sqft_raw 
    - 800.0 * age_raw 
    - 4000.0 * dist_raw 
    + 25000.0 * lot_raw 
    + rng_scale.normal(0, 25000, size=n_sc)
)

X_unscaled = np.column_stack([sqft_raw, age_raw, dist_raw, lot_raw])
y_raw = price_raw

X_tr_sc, X_te_sc, y_tr_sc, y_te_sc = train_test_split(X_unscaled, y_raw, test_size=0.25, random_state=RANDOM_STATE)

# 1. Unscaled Ridge
unscaled_ridge = Ridge(alpha=100.0).fit(X_tr_sc, y_tr_sc)
unscaled_pred = unscaled_ridge.predict(X_te_sc)
unscaled_rmse = np.sqrt(mean_squared_error(y_te_sc, unscaled_pred))

# 2. Scaled Ridge (Pipeline)
scaled_ridge_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Ridge(alpha=100.0))
])
scaled_ridge_pipe.fit(X_tr_sc, y_tr_sc)
scaled_pred = scaled_ridge_pipe.predict(X_te_sc)
scaled_rmse = np.sqrt(mean_squared_error(y_te_sc, scaled_pred))

# 3. Unscaled Lasso
unscaled_lasso = Lasso(alpha=500.0, random_state=RANDOM_STATE).fit(X_tr_sc, y_tr_sc)
unscaled_l_pred = unscaled_lasso.predict(X_te_sc)
unscaled_l_rmse = np.sqrt(mean_squared_error(y_te_sc, unscaled_l_pred))

# 4. Scaled Lasso (Pipeline)
scaled_lasso_pipe = Pipeline([
    ('scaler', StandardScaler()),
    ('model', Lasso(alpha=500.0, random_state=RANDOM_STATE))
])
scaled_lasso_pipe.fit(X_tr_sc, y_tr_sc)
scaled_l_pred = scaled_lasso_pipe.predict(X_te_sc)
scaled_l_rmse = np.sqrt(mean_squared_error(y_te_sc, scaled_l_pred))

df_scaling_results = pd.DataFrame([
    {'Configuration': 'Ridge (Unscaled Features)', 'Test RMSE': unscaled_rmse, 'Status': 'Distorted by raw units'},
    {'Configuration': 'Ridge (StandardScaler Pipeline)', 'Test RMSE': scaled_rmse, 'Status': 'Equally penalized'},
    {'Configuration': 'Lasso (Unscaled Features)', 'Test RMSE': unscaled_l_rmse, 'Status': 'Erratic feature selection'},
    {'Configuration': 'Lasso (StandardScaler Pipeline)', 'Test RMSE': scaled_l_rmse, 'Status': 'Principled feature selection'}
])

print("Impact of Feature Scaling on Regularized Regression Generalization:")
print("=" * 80)
display(df_scaling_results.style.format({'Test RMSE': '${:,.2f}'}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 10: POLYNOMIAL REGRESSION WITH REGULARIZATION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 10: Polynomial Regression with Regularization

In Chapter 2, we witnessed unregularized high-degree polynomials oscillate wildly due to numerical instability and noise overfitting.
Now, we apply **regularization to control polynomial complexity**.

### 10.1 Taming High-Degree Polynomials with Ridge and Lasso

By combining `PolynomialFeatures(degree=6)` with `StandardScaler()` and `Ridge(alpha=10.0)` in a scikit-learn `Pipeline`, we grant the model the capacity to capture non-linear curvature while the penalty term $\|\boldsymbol{\beta}\|_2^2$ prevents high-order coefficients from exploding.

Let us compare:
1. Unregularized Degree-6 Polynomial (OLS)
2. Ridge Degree-6 Polynomial ($\alpha = 5.0$)
3. Lasso Degree-6 Polynomial ($\alpha = 0.05$)
4. The True Function $f(x)$"""))

    # -------------------------------------------------------------------------
    # CODE CELL: POLYNOMIAL REGULARIZATION DEMO
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Fit Degree-6 Polynomial across estimators on our chapter 2 non-linear dataset
deg = 6

# 1. Unregularized OLS
pipe_poly_ols = Pipeline([
    ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])
pipe_poly_ols.fit(x_train.reshape(-1, 1), y_train)

# 2. Regularized Ridge
pipe_poly_ridge = Pipeline([
    ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
    ('scaler', StandardScaler()),
    ('model', Ridge(alpha=5.0))
])
pipe_poly_ridge.fit(x_train.reshape(-1, 1), y_train)

# 3. Regularized Lasso
pipe_poly_lasso = Pipeline([
    ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
    ('scaler', StandardScaler()),
    ('model', Lasso(alpha=0.03, random_state=RANDOM_STATE))
])
pipe_poly_lasso.fit(x_train.reshape(-1, 1), y_train)

# Evaluate on Validation Data
val_rmse_ols = np.sqrt(mean_squared_error(y_val, pipe_poly_ols.predict(x_val.reshape(-1, 1))))
val_rmse_ridge = np.sqrt(mean_squared_error(y_val, pipe_poly_ridge.predict(x_val.reshape(-1, 1))))
val_rmse_lasso = np.sqrt(mean_squared_error(y_val, pipe_poly_lasso.predict(x_val.reshape(-1, 1))))

print(f"Degree-6 Polynomial Performance on Holdout Validation Data:")
print(f"  Unregularized OLS Val RMSE : {val_rmse_ols:.4f}  (High variance overfit)")
print(f"  Ridge Regularized Val RMSE : {val_rmse_ridge:.4f}  (Smooth shrinkage)")
print(f"  Lasso Regularized Val RMSE : {val_rmse_lasso:.4f}  (Sparse polynomial)")

# Plot Fitted Curves
plt.figure()
plt.scatter(x_train, y_train, edgecolors='black', alpha=0.5, label='Training Data')
plt.plot(x_dense, y_dense, 'k--', linewidth=2, label='True Function f(x)')
plt.plot(x_dense, pipe_poly_ols.predict(x_dense.reshape(-1, 1)), 'r:', linewidth=2, label='Unregularized OLS (Degree 6)')
plt.plot(x_dense, pipe_poly_ridge.predict(x_dense.reshape(-1, 1)), 'b-', linewidth=2, label='Ridge (alpha=5.0)')
plt.plot(x_dense, pipe_poly_lasso.predict(x_dense.reshape(-1, 1)), 'g-.', linewidth=2, label='Lasso (alpha=0.03)')
plt.xlabel('Feature x')
plt.ylabel('Target y')
plt.title('Taming Polynomial Overfitting via Ridge and Lasso Regularization')
plt.ylim(-1.5, 2.0)
plt.legend()
plt.show()"""))

    # -------------------------------------------------------------------------
    # CHAPTER 11: REGULARIZATION STRENGTH AND COEFFICIENT PATHS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 11: Regularization Strength and Coefficient Paths

A **Coefficient Path** traces the numerical value of each parameter $\beta_j$ as a continuous function of the regularization hyperparameter $\alpha$.

By plotting coefficient paths on a logarithmic scale ($\log_{10}(\alpha)$), we can visually inspect:
1. **Weak Regularization ($\alpha \to 0$)**: Coefficients converge to their unregularized OLS values.
2. **Smooth Ridge Shrinkage**: Ridge coefficients contract proportionally toward zero as $\alpha$ increases, but never hit zero.
3. **Lasso Sparsity Thresholds**: Lasso coefficients drop to zero sequentially. Features that hit zero earlier are less predictive or more redundant.
4. **Over-Regularization ($\alpha \to \infty$)**: All coefficients collapse to zero, leaving only the constant intercept.

Let us compute and visualize the full coefficient paths for Ridge and Lasso on our standardized sparse dataset."""))

    # -------------------------------------------------------------------------
    # CODE CELL: COEFFICIENT PATHS IMPLEMENTATION
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate log-spaced grid of alpha values across 7 orders of magnitude
alphas_grid = np.logspace(-3, 4, 120)

# Compute Ridge Coefficient Path
ridge_coef_path = []
for a in alphas_grid:
    r_fit = Ridge(alpha=a).fit(X_sparse_scaled, y_sparse)
    ridge_coef_path.append(r_fit.coef_)
ridge_coef_path = np.array(ridge_coef_path)

# Compute Lasso Coefficient Path
lasso_coef_path = []
for a in alphas_grid:
    l_fit = Lasso(alpha=a, random_state=RANDOM_STATE, max_iter=5000).fit(X_sparse_scaled, y_sparse)
    lasso_coef_path.append(l_fit.coef_)
lasso_coef_path = np.array(lasso_coef_path)

# Plot 1: Ridge Coefficient Path
plt.figure()
for j in range(p_s):
    # Highlight true active features (first 4) with solid lines, noise with dotted lines
    if j < 4:
        plt.plot(alphas_grid, ridge_coef_path[:, j], linewidth=2, label=f'Active Feature x{j+1}')
    else:
        plt.plot(alphas_grid, ridge_coef_path[:, j], ':', alpha=0.5)

plt.xscale('log')
plt.xlabel('Regularization Strength alpha (log scale)')
plt.ylabel('Coefficient Magnitude beta_j')
plt.title('Ridge Coefficient Path (L2): Continuous Asymptotic Shrinkage toward Zero')
plt.axhline(0, color='black', linestyle='--', alpha=0.3)
plt.legend()
plt.show()

# Plot 2: Lasso Coefficient Path
plt.figure()
for j in range(p_s):
    if j < 4:
        plt.plot(alphas_grid, lasso_coef_path[:, j], linewidth=2, label=f'Active Feature x{j+1}')
    else:
        plt.plot(alphas_grid, lasso_coef_path[:, j], ':', alpha=0.5)

plt.xscale('log')
plt.xlabel('Regularization Strength alpha (log scale)')
plt.ylabel('Coefficient Magnitude beta_j')
plt.title('Lasso Coefficient Path (L1): Exact Sparsity and Feature Elimination')
plt.axhline(0, color='black', linestyle='--', alpha=0.3)
plt.legend()
plt.show()"""))

    return cells
