"""
part09_metrics_and_pipelines.py
Chapters 16, 17, & 18 for Week 9 Day 61:
- Chapter 16: Evaluation Metrics and Model Validation
- Chapter 17: Linear Regression with Leakage-Safe Scikit-Learn Pipelines
- Chapter 18: Regularization (Ridge vs. Lasso) and the Bias-Variance Trade-Off
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 16 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 16: Evaluation Metrics and Model Validation

### 16.1 Mathematical Definitions of Core Regression Metrics
To objectively assess predictive quality, we define five foundational regression metrics:

1. **Mean Absolute Error (MAE)**:
   $$\\text{MAE} = \\frac{1}{n} \\sum_{i=1}^n |y_i - \\hat{y}_i|$$
   - Units: Identical to the target $y$ (e.g., dollars).
   - Property: Robust to extreme outliers; linear penalty gradient.
2. **Mean Squared Error (MSE)**:
   $$\\text{MSE} = \\frac{1}{n} \\sum_{i=1}^n (y_i - \\hat{y}_i)^2$$
   - Units: Squared target units (e.g., $\\text{dollars}^2$).
   - Property: Differentiable everywhere; heavily penalizes large errors.
3. **Root Mean Squared Error (RMSE)**:
   $$\\text{RMSE} = \\sqrt{\\text{MSE}} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^n (y_i - \\hat{y}_i)^2}$$
   - Units: Restored to original target units ($).
   - Relationship to MAE: $\\text{RMSE} \\ge \\text{MAE}$, with equality holding if and only if all errors are identical in absolute magnitude. The ratio $\\frac{\\text{RMSE}}{\\text{MAE}}$ serves as a diagnostic of error variance dispersion.
4. **Coefficient of Determination ($R^2$)**:
   $$R^2 = 1 - \\frac{\\text{RSS}}{\\text{TSS}} = 1 - \\frac{\\sum_{i=1}^n (y_i - \\hat{y}_i)^2}{\\sum_{i=1}^n (y_i - \\bar{y})^2}$$
   - Measures the proportion of target variance explained by the model relative to a trivial mean baseline $\\bar{y}$.
   - **Can $R^2$ be Negative?** YES! On out-of-sample validation data or models without an intercept, a model that predicts worse than the training mean $\\bar{y}$ yields $\\text{RSS} > \\text{TSS}$, producing $R^2 < 0$.
5. **Adjusted $R^2$ ($R^2_{\\text{adj}}$)**:
   $$R^2_{\\text{adj}} = 1 - \\left[ \\frac{(1 - R^2)(n - 1)}{n - p - 1} \\right] = 1 - \\frac{\\text{RSS} / (n - p - 1)}{\\text{TSS} / (n - 1)}$$
   - Corrects for the mechanical mathematical fact that adding any arbitrary feature to an OLS model *never* decreases in-sample $R^2$. It penalizes the addition of uninformative predictors.
   - **Crucial Limitation**: Adjusted $R^2$ is an *in-sample heuristic* computed under classical assumptions. It is **never a replacement for held-out cross-validation**!"""))

    # -------------------------------------------------------------------------
    # CHAPTER 16 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 16: Verification of Regression Metrics: Scratch NumPy vs Scikit-Learn
def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray, p_features: int) -> Dict[str, float]:
    \"\"\"
    Calculate MAE, MSE, RMSE, R2, and Adjusted R2 from scratch using NumPy.
    \"\"\"
    y_true_arr = np.asarray(y_true, dtype=np.float64).ravel()
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).ravel()
    n_samples = len(y_true_arr)

    errors = y_true_arr - y_pred_arr
    mae = float(np.mean(np.abs(errors)))
    mse = float(np.mean(errors ** 2))
    rmse = float(np.sqrt(mse))

    tss = float(np.sum((y_true_arr - np.mean(y_true_arr)) ** 2))
    rss = float(np.sum(errors ** 2))

    r2 = 1.0 - (rss / tss) if tss > 0 else 0.0

    # Adjusted R2 with degrees of freedom correction
    dof_total = n_samples - 1
    dof_resid = n_samples - p_features - 1
    if dof_resid > 0:
        r2_adj = 1.0 - ((1.0 - r2) * (dof_total / dof_resid))
    else:
        r2_adj = float('nan')

    return {
        'MAE': mae,
        'MSE': mse,
        'RMSE': rmse,
        'R2': r2,
        'R2_Adj': r2_adj
    }

# Small numerical test fixture
y_test_toy = np.array([100.0, 150.0, 200.0, 250.0, 300.0])
y_pred_toy = np.array([110.0, 140.0, 210.0, 240.0, 310.0])
p_toy = 1

metrics_manual = compute_regression_metrics(y_test_toy, y_pred_toy, p_features=p_toy)
metrics_sk = {
    'MAE': float(mean_absolute_error(y_test_toy, y_pred_toy)),
    'MSE': float(mean_squared_error(y_test_toy, y_pred_toy)),
    'RMSE': float(np.sqrt(mean_squared_error(y_test_toy, y_pred_toy))),
    'R2': float(r2_score(y_test_toy, y_pred_toy))
}

print("Metrics Verification on Numerical Fixture:")
for k in metrics_sk:
    print(f"  {k:6s} | Manual: {metrics_manual[k]:10.4f} | Scikit-Learn: {metrics_sk[k]:10.4f}")
    assert np.isclose(metrics_manual[k], metrics_sk[k]), f"Mismatch in {k}!"
print(f"  R2_Adj | Manual: {metrics_manual['R2_Adj']:10.4f} | (No direct sklearn function)")
print("Verification Passed: Manual metric engine agrees with Scikit-Learn perfectly.")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 17 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 17: Linear Regression with Scikit-Learn Pipelines

### 17.1 The Threat of Data Leakage in Preprocessing
A classic vulnerability in predictive modeling is **preprocessing leakage**:
- Calculating the mean and standard deviation for `StandardScaler` across the entire dataset prior to splitting leaks information from future test records into training representations.
- Performing feature selection or polynomial generation on the entire dataset leads to over-optimistic cross-validation scores that fail to generalize to production.

#### The Pipeline Solution:
In scikit-learn, `Pipeline` binds preprocessing transformers (`SimpleImputer`, `StandardScaler`, `ColumnTransformer`) and estimators (`LinearRegression`, `Ridge`, `Lasso`) into a unified composite object. When cross-validation is invoked, transformations are fitted strictly on training folds and applied out-of-fold to validation folds.

---

### 17.2 Why Feature Scaling Matters for Regularized Models
- **For Ordinary Least Squares (OLS)**: In exact infinite-precision arithmetic, scaling features by a non-zero diagonal matrix $\\mathbf{D}$ does not alter predictions ($\\hat{\\mathbf{y}} = \\mathbf{X}\\mathbf{D}(\\mathbf{D}\\mathbf{X}^T\\mathbf{X}\\mathbf{D})^{-1}\\mathbf{D}\\mathbf{X}^T\\mathbf{y} = \\mathbf{X}(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$).
- **For Regularized Models (Ridge / Lasso)**: Regularization penalizes the magnitude of coefficients ($\\sum \\beta_j^2$ or $\\sum |\\beta_j|$). If `area_sqft` is on a scale of $10^3$ (slope $\\approx 175$) and `bathrooms` is on a scale of $10^0$ (slope $\\approx 14{,}000$), an isotropic penalty will penalize the bathroom coefficient $6{,}400$ times more heavily! **Standardizing features to zero mean and unit variance is mandatory for regularized linear models**."""))

    # -------------------------------------------------------------------------
    # CHAPTER 17 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 17: Partitioning and Leakage-Safe Pipeline Construction
# 1. Establish pristine 80/20 train/test partition
X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
    df_housing[feature_cols], df_housing['price'],
    test_size=0.20, random_state=RANDOM_STATE
)

print(f"Dataset Partitions:")
print(f"  Training Set   : {X_train_raw.shape[0]} rows (80%)")
print(f"  Untouched Test : {X_test_raw.shape[0]} rows (20%) - Strictly frozen for final capstone!")

# 2. Preprocessor construction via ColumnTransformer
numeric_transformer = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, feature_cols)
    ]
)

# 3. Model Pipeline definitions
pipelines = {
    'OLS Linear Regression': Pipeline([
        ('prep', preprocessor),
        ('model', LinearRegression())
    ]),
    'Ridge Regression (alpha=10.0)': Pipeline([
        ('prep', preprocessor),
        ('model', Ridge(alpha=10.0, random_state=RANDOM_STATE))
    ]),
    'Lasso Regression (alpha=100.0)': Pipeline([
        ('prep', preprocessor),
        ('model', Lasso(alpha=100.0, random_state=RANDOM_STATE))
    ]),
}

# 4. Rigorous 5-Fold Cross-Validation on Development Data
cv_results_list = []
kf_5 = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for name, pipe in pipelines.items():
    scores = cross_validate(
        pipe, X_train_raw, y_train_raw,
        cv=kf_5,
        scoring=['neg_root_mean_squared_error', 'r2'],
        return_train_score=True
    )
    cv_results_list.append({
        'Model Architecture': name,
        'Train RMSE ($)': -np.mean(scores['train_neg_root_mean_squared_error']),
        'Val CV RMSE ($)': -np.mean(scores['test_neg_root_mean_squared_error']),
        'Val RMSE Std ($)': np.std(scores['test_neg_root_mean_squared_error']),
        'Val CV R2': np.mean(scores['test_r2'])
    })

df_cv_summary = pd.DataFrame(cv_results_list)
print("\\n5-Fold Cross-Validation Performance on Development Set:")
print(df_cv_summary.round(2).to_string(index=False))
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 18 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 18: Regularization and the Bias-Variance Trade-Off

### 18.1 Mathematical Formulations: Ridge vs. Lasso

#### 1. Ridge Regression ($L_2$ Regularization)
Hoerl and Kennard (1970) introduced Ridge regression to resolve collinear ill-conditioning:
$$J_{\\text{Ridge}}(\\boldsymbol{\\beta}) = \\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\alpha \\|\\boldsymbol{\\beta}\\|_2^2 = \\sum_{i=1}^n (y_i - \\mathbf{x}_i^T\\boldsymbol{\\beta})^2 + \\alpha \\sum_{j=1}^p \\beta_j^2$$

Setting the gradient to zero yields the **Ridge Normal Equations**:
$$\\nabla_{\\boldsymbol{\\beta}} J_{\\text{Ridge}} = -2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta} + 2\\alpha\\boldsymbol{\\beta} = \\mathbf{0}$$
$$(\\mathbf{X}^T\\mathbf{X} + \\alpha \\mathbf{I})\\hat{\\boldsymbol{\\beta}}_{\\text{Ridge}} = \\mathbf{X}^T\\mathbf{y} \\implies \\hat{\\boldsymbol{\\beta}}_{\\text{Ridge}} = (\\mathbf{X}^T\\mathbf{X} + \\alpha \\mathbf{I})^{-1}\\mathbf{X}^T\\mathbf{y}$$

- **Mathematical Invertibility Guarantee**: Even if $\\mathbf{X}^T\\mathbf{X}$ is completely singular (rank deficient, $p > n$), adding $\\alpha \\mathbf{I}$ shifts every eigenvalue strictly positive by $\\alpha > 0$. Hence, $(\\mathbf{X}^T\\mathbf{X} + \\alpha \\mathbf{I})$ is guaranteed to be strictly positive-definite and invertible!
- **Shrinkage Mechanism**: Ridge shrinks all coefficients proportionally toward zero, but never forces them to be exactly zero.

---

#### 2. Lasso Regression ($L_1$ Regularization)
Robert Tibshirani (1996) formulated the Least Absolute Shrinkage and Selection Operator:
$$J_{\\text{Lasso}}(\\boldsymbol{\\beta}) = \\frac{1}{2n} \\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 + \\alpha \\sum_{j=1}^p |\\beta_j|$$

- **Exact Sparsity & Feature Selection**: Because the $L_1$ ball constraint $\\sum |\\beta_j| \\le C$ has sharp corners (vertices) situated directly on the coordinate axes, the elliptical quadratic loss contours frequently make contact at these corners. At a corner, one or more coefficients are **driven identically to zero**, performing automatic feature selection!
- **Scikit-Learn Note**: Scikit-learn scales the RSS term by $\\frac{1}{2n}$, so penalty parameters must be adjusted accordingly when comparing with raw textbook formulas.

---

### 18.2 Regularization Paths
Let us trace how the coefficients of our model contract as the penalty parameter $\\alpha$ increases over seven orders of magnitude."""))

    # -------------------------------------------------------------------------
    # CHAPTER 18 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 18: Regularization Trace Paths: Ridge vs Lasso
alphas = np.logspace(-1, 5, 60)

# Pre-transform features for pure mathematical path tracing
X_tr_scaled = preprocessor.fit_transform(X_train_raw)

ridge_coefs = []
lasso_coefs = []

for a in alphas:
    r_mod = Ridge(alpha=a, random_state=RANDOM_STATE).fit(X_tr_scaled, y_train_raw)
    l_mod = Lasso(alpha=a, random_state=RANDOM_STATE, max_iter=5000).fit(X_tr_scaled, y_train_raw)
    ridge_coefs.append(r_mod.coef_)
    lasso_coefs.append(l_mod.coef_)

ridge_coefs = np.array(ridge_coefs)
lasso_coefs = np.array(lasso_coefs)
print("Regularization trace matrices computed successfully.")
"""))

    cells.append(("code", """# Figure 18: Ridge Coefficient Shrinkage Path
plt.figure(figsize=(8, 5))
for feat_idx in range(len(feature_cols)):
    plt.plot(alphas, ridge_coefs[:, feat_idx], label=feature_cols[feat_idx])
plt.xscale('log')
plt.title("Figure 18: Ridge (L2) Regularization Path: Smooth Asymptotic Shrinkage")
plt.xlabel("Regularization Strength $\\\\alpha$ (log scale)")
plt.ylabel("Standardized Coefficient Value ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("code", """# Figure 19: Lasso Coefficient Sparsity Path
plt.figure(figsize=(8, 5))
for feat_idx in range(len(feature_cols)):
    plt.plot(alphas, lasso_coefs[:, feat_idx], label=feature_cols[feat_idx])
plt.axvline(x=2000, linestyle="--", label="Feature Pruning Region")
plt.xscale('log')
plt.title("Figure 19: Lasso (L1) Regularization Path: Exact Coordinate Sparsity")
plt.xlabel("Regularization Strength $\\\\alpha$ (log scale)")
plt.ylabel("Standardized Coefficient Value ($)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part09_metrics_and_pipelines.py generated {len(c)} cells successfully.")
