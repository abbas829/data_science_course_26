"""
part03_regularization_mathematics.py
Chapters 5, 6, 7 & 8 for Week 10 Day 64:
- Chapter 5: Why Regularization Works
- Chapter 6: Ridge Regression: L2 Regularization
- Chapter 7: Lasso Regression: L1 Regularization
- Chapter 8: Elastic Net: Combining L1 and L2
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 5: WHY REGULARIZATION WORKS
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 5: Why Regularization Works

In multiple linear regression, Ordinary Least Squares minimizes the residual sum of squares:
$$\hat{\boldsymbol{\beta}}_{\text{OLS}} = \arg\min_{\boldsymbol{\beta}} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 = (\mathbf{X}^T \mathbf{X})^{-1} \mathbf{X}^T \mathbf{y}$$

While OLS is the Best Linear Unbiased Estimator (BLUE) under Gauss-Markov assumptions, it suffers severe, fatal failure modes in applied data science:
1. **Multicollinearity**: When features are strongly correlated, $\mathbf{X}^T \mathbf{X}$ becomes ill-conditioned ($\det(\mathbf{X}^T \mathbf{X}) \approx 0$). Inverting the matrix causes parameter variance $\text{Var}(\hat{\boldsymbol{\beta}}) = \sigma^2 (\mathbf{X}^T \mathbf{X})^{-1}$ to explode, producing astronomical, unstable coefficients that cancel each other out ($+500,000$ and $-499,990$).
2. **High Dimensionality ($p \approx n$ or $p > n$)**: When the number of features approaches or exceeds the number of observations, $\mathbf{X}^T \mathbf{X}$ is singular and non-invertible. Infinitely many parameter vectors fit the training data perfectly with zero residual error.
3. **Overfitting to Noise**: In flexible models (polynomials, interactions), OLS fits both the true signal and idiosyncratic sample noise.

### 5.1 The Regularized Optimization Objective

Regularization resolves this by adding a **complexity penalty** to the loss function:

$$\text{Objective}(\boldsymbol{\beta}) = \underbrace{\mathcal{L}_{\text{data}}(\mathbf{y}, \mathbf{X}\boldsymbol{\beta})}_{\text{Data-Fit Loss (e.g., RSS)}} + \underbrace{\lambda \cdot \Omega(\boldsymbol{\beta})}_{\text{Complexity Penalty}}$$

Where:
- $\mathcal{L}_{\text{data}}$ measures how well the model predicts the training target.
- $\Omega(\boldsymbol{\beta})$ is a convex penalty function that measures the magnitude, norm, or complexity of the parameter vector.
- $\lambda \ge 0$ (or $\alpha$ in `scikit-learn`) is the **regularization hyperparameter**:
  - As $\lambda \to 0$, the penalty vanishes, recovering Ordinary Least Squares.
  - As $\lambda \to \infty$, the penalty dominates, forcing all slope coefficients toward zero ($\hat{\boldsymbol{\beta}} \to \mathbf{0}$) and leaving only the baseline intercept $\bar{y}$.

By accepting a small amount of **bias**, regularization dramatically reduces parameter **variance**, yielding a substantial net reduction in expected prediction error.

---

# Chapter 6: Ridge Regression: L2 Regularization

### 6.1 Mathematical Formulation of Ridge Regression

**Ridge Regression** (Tikhonov Regularization) penalizes the squared Euclidean ($L_2$) norm of the coefficient vector:

$$\hat{\boldsymbol{\beta}}_{\text{Ridge}} = \arg\min_{\boldsymbol{\beta}} \left[ \sum_{i=1}^n (y_i - \beta_0 - \sum_{j=1}^p X_{ij}\beta_j)^2 + \lambda \sum_{j=1}^p \beta_j^2 \right]$$

In matrix notation:
$$\hat{\boldsymbol{\beta}}_{\text{Ridge}} = \arg\min_{\boldsymbol{\beta}} \left[ \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \lambda \|\boldsymbol{\beta}\|_2^2 \right]$$

#### Why the Intercept ($\beta_0$) Is Never Penalized:
Notice that the penalty sum runs from $j=1$ to $p$; **the intercept $\beta_0$ is strictly excluded from the penalty**.
Why? The intercept represents the global baseline expected value of $y$ when all features are zero. If we penalized $\beta_0$, shifting the target by an arbitrary constant ($y \to y + 10,000$) would fundamentally alter the slope coefficients. A sound model must be invariant to vertical translations of the target.

---

### 6.2 Closed-Form Analytical Solution

Unlike OLS, which requires $\mathbf{X}^T \mathbf{X}$ to be full rank, Ridge regression possesses a guaranteed unique analytical solution:

$$\hat{\boldsymbol{\beta}}_{\text{Ridge}} = (\mathbf{X}_c^T \mathbf{X}_c + \lambda \mathbf{I}_p)^{-1} \mathbf{X}_c^T \mathbf{y}_c$$

Where $\mathbf{X}_c$ and $\mathbf{y}_c$ are centered data ($\mathbf{X}_c = \mathbf{X} - \bar{\mathbf{X}}$, $\mathbf{y}_c = \mathbf{y} - \bar{y}$), $\mathbf{I}_p$ is the $p \times p$ identity matrix, and the unpenalized intercept is:
$$\beta_0 = \bar{y} - \bar{\mathbf{X}} \hat{\boldsymbol{\beta}}_{\text{Ridge}}$$

**Why Ridge Stabilizes Ill-Conditioned Systems**:
Adding $\lambda \mathbf{I}_p$ adds positive mass $\lambda > 0$ to every eigenvalue of $\mathbf{X}^T \mathbf{X}$:
$$\text{Eigenvalues}(\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I}) = \kappa_j + \lambda > 0$$
Even if $\mathbf{X}^T \mathbf{X}$ has zero eigenvalues (is completely singular), $\mathbf{X}^T \mathbf{X} + \lambda \mathbf{I}$ is **strictly positive-definite and unconditionally invertible**.

Let us implement Ridge regression from scratch using matrix algebra and verify it against `scikit-learn`."""))

    # -------------------------------------------------------------------------
    # CODE CELL: MANUAL RIDGE VS SCIKIT-LEARN RIDGE
    # -------------------------------------------------------------------------
    cells.append(("code", r"""def manual_ridge_fit(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[float, np.ndarray]:
    '''
    Fits Ridge Regression from first principles using matrix algebra:
    Solves beta = (X_c^T X_c + alpha * I)^(-1) X_c^T y_c on centered data.
    The intercept is unpenalized: beta_0 = y_mean - X_mean @ beta.
    Matches scikit-learn Ridge(alpha=alpha, fit_intercept=True).
    '''
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n_samples, n_features = X.shape
    
    # 1. Center features and target
    X_mean = np.mean(X, axis=0)
    y_mean = np.mean(y)
    X_centered = X - X_mean
    y_centered = y - y_mean
    
    # 2. Add alpha to the diagonal of X_c^T X_c
    XtX = X_centered.T @ X_centered
    ridge_matrix = XtX + alpha * np.eye(n_features)
    
    # 3. Solve linear system (X_c^T X_c + alpha * I) beta = X_c^T y_c
    beta = np.linalg.solve(ridge_matrix, X_centered.T @ y_centered)
    
    # 4. Recover unpenalized intercept
    intercept = float(y_mean - X_mean @ beta)
    
    return intercept, beta

# Test on synthetic dataset with 5 correlated features
rng_ridge = np.random.default_rng(42)
n_obs = 100
X_base = rng_ridge.normal(0, 1, size=(n_obs, 2))
# Create 3 strongly collinear features
X_corr1 = X_base[:, 0] + rng_ridge.normal(0, 0.1, size=n_obs)
X_corr2 = X_base[:, 1] + rng_ridge.normal(0, 0.1, size=n_obs)
X_corr3 = 0.5 * X_base[:, 0] + 0.5 * X_base[:, 1] + rng_ridge.normal(0, 0.05, size=n_obs)
X_test_ridge = np.column_stack([X_base, X_corr1, X_corr2, X_corr3])
y_test_ridge = 15.0 + 3.0 * X_test_ridge[:, 0] - 2.5 * X_test_ridge[:, 1] + rng_ridge.normal(0, 0.5, size=n_obs)

test_alpha = 10.0

# 1. Manual matrix solution
man_intercept, man_coefs = manual_ridge_fit(X_test_ridge, y_test_ridge, alpha=test_alpha)

# 2. Scikit-learn Ridge
sk_ridge = Ridge(alpha=test_alpha, fit_intercept=True)
sk_ridge.fit(X_test_ridge, y_test_ridge)

# 3. Verify exact numerical match
assert np.isclose(man_intercept, sk_ridge.intercept_), "Intercept mismatch!"
assert np.allclose(man_coefs, sk_ridge.coef_), "Coefficient mismatch!"

print("Manual Matrix Algebra vs. scikit-learn Ridge Verification:")
print("=" * 65)
print(f"Alpha (Regularization Strength): {test_alpha}")
print(f"Intercept Match               : Manual={man_intercept:.6f} | scikit-learn={sk_ridge.intercept_:.6f}")
print("Coefficient Comparison:")
for j in range(len(man_coefs)):
    print(f"  Feature x{j+1}: Manual={man_coefs[j]:10.6f} | scikit-learn={sk_ridge.coef_[j]:10.6f}")
print("=" * 65)
print("Manual Ridge solver matches scikit-learn Ridge to machine precision!")"""))

    # -------------------------------------------------------------------------
    # MARKDOWN & CODE: RIDGE SHRINKAGE VS OLS INSTABILITY
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""### 6.3 Ridge Shrinkage vs. OLS Instability

Let us compare OLS against Ridge across a range of regularization values on this multicollinear dataset.
Notice how OLS coefficients are blown up with massive, opposing signs due to correlation, while Ridge shrinks them smoothly into stable, reasonable magnitudes."""))

    cells.append(("code", r"""# Fit OLS
ols_fit = LinearRegression().fit(X_test_ridge, y_test_ridge)

# Fit Ridge across alphas: 0.1, 1.0, 10.0, 100.0, 1000.0
alpha_values = [0.01, 1.0, 10.0, 100.0, 1000.0]
comparison_rows = []

comparison_rows.append({
    'Model / Alpha': 'OLS (alpha=0)',
    'x1': ols_fit.coef_[0],
    'x2': ols_fit.coef_[1],
    'x3 (corr x1)': ols_fit.coef_[2],
    'x4 (corr x2)': ols_fit.coef_[3],
    'x5 (linear comb)': ols_fit.coef_[4],
    'L2 Norm ||beta||': np.linalg.norm(ols_fit.coef_)
})

for a in alpha_values:
    r_mod = Ridge(alpha=a).fit(X_test_ridge, y_test_ridge)
    comparison_rows.append({
        'Model / Alpha': f'Ridge (alpha={a})',
        'x1': r_mod.coef_[0],
        'x2': r_mod.coef_[1],
        'x3 (corr x1)': r_mod.coef_[2],
        'x4 (corr x2)': r_mod.coef_[3],
        'x5 (linear comb)': r_mod.coef_[4],
        'L2 Norm ||beta||': np.linalg.norm(r_mod.coef_)
    })

df_ridge_comp = pd.DataFrame(comparison_rows)
print("OLS vs. Ridge Coefficient Shrinkage Under Multicollinearity:")
print("=" * 85)
display(df_ridge_comp.style.format({
    'x1': '{:.3f}', 'x2': '{:.3f}', 'x3 (corr x1)': '{:.3f}',
    'x4 (corr x2)': '{:.3f}', 'x5 (linear comb)': '{:.3f}',
    'L2 Norm ||beta||': '{:.3f}'
}))"""))

    # -------------------------------------------------------------------------
    # CHAPTER 7: LASSO REGRESSION
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 7: Lasso Regression: L1 Regularization

### 7.1 Mathematical Formulation of Lasso

The **Least Absolute Shrinkage and Selection Operator (Lasso)** penalizes the sum of the absolute values of the coefficients ($L_1$ norm):

$$\hat{\boldsymbol{\beta}}_{\text{Lasso}} = \arg\min_{\boldsymbol{\beta}} \left[ \frac{1}{2n} \sum_{i=1}^n (y_i - \beta_0 - \sum_{j=1}^p X_{ij}\beta_j)^2 + \alpha \sum_{j=1}^p |\beta_j| \right]$$

#### Why Lasso Enforces Exact Sparsity (Zero Coefficients):
Why does Ridge shrink coefficients toward zero, while Lasso sets coefficients **exactly to zero**?
Consider the geometry of the optimization in two dimensions:

```
          Beta_2                                Beta_2
            ^                                     ^
            |       /---\                         |       /\
            |      /     \                        |      /  \
     -------+-----+-------+-----> Beta_1   -------+-----+----+-----> Beta_1
            |      \     /                        |      \  /
            |       \---/                         |       \/
            v                                     v
       Ridge: L2 Ball (Smooth Sphere)         Lasso: L1 Polytope (Sharp Corners)
```

1. **Ridge ($L_2$ Norm)**: The constraint region $\|\boldsymbol{\beta}\|_2^2 \le t$ is a smooth hypersphere without corners. The elliptical contours of the data-fit error meet the sphere at tangency points that almost never coincide with the coordinate axes ($\beta_j = 0$). Thus, coefficients shrink asymptotically toward zero, but never hit zero exactly.
2. **Lasso ($L_1$ Norm)**: The constraint region $\|\boldsymbol{\beta}\|_1 \le t$ is a diamond-shaped polytope with sharp corners situated directly on the coordinate axes ($\beta_j = 0$). Because the corners stick out, the expanding elliptical contours of the loss function frequently intersect the constraint region at a corner, driving one or more coefficients **identically to zero**.

---

### 7.2 Automatic Feature Selection Experiment

Let us simulate a high-dimensional regression problem:
- We generate $n = 120$ samples with $p = 20$ candidate features.
- **Informative Features**: Only the first 4 features ($x_1, x_2, x_3, x_4$) have true non-zero coefficients ($[5.0, -4.0, 3.0, -2.5]$).
- **Pure Noise Features**: The remaining 16 features ($x_5, \dots, x_{20}$) are pure Gaussian noise with true coefficients of $0.0$.

Let us fit OLS, Ridge, and Lasso, and observe which coefficients survive."""))

    # -------------------------------------------------------------------------
    # CODE CELL: LASSO SPARSITY DEMO
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate Sparse Dataset
rng_sparse = np.random.default_rng(42)
n_s, p_s = 120, 20
X_sparse = rng_sparse.normal(0, 1, size=(n_s, p_s))

# True coefficients: 4 active, 16 noise
true_beta = np.zeros(p_s)
true_beta[:4] = [5.0, -4.0, 3.0, -2.5]

y_sparse = 10.0 + X_sparse @ true_beta + rng_sparse.normal(0, 0.75, size=n_s)

# Standardize features for fair comparison
scaler_sparse = StandardScaler()
X_sparse_scaled = scaler_sparse.fit_transform(X_sparse)

# Fit OLS, Ridge, and Lasso
m_ols = LinearRegression().fit(X_sparse_scaled, y_sparse)
m_ridge = Ridge(alpha=15.0).fit(X_sparse_scaled, y_sparse)
m_lasso = Lasso(alpha=0.45, random_state=RANDOM_STATE).fit(X_sparse_scaled, y_sparse)

coef_df = pd.DataFrame({
    'Feature': [f'x{j+1}' for j in range(p_s)],
    'True Weight': true_beta,
    'OLS Weight': m_ols.coef_,
    'Ridge Weight': m_ridge.coef_,
    'Lasso Weight': m_lasso.coef_
})

# Display first 8 features (4 signal, 4 noise)
print("Coefficient Recovery: OLS vs. Ridge vs. Lasso:")
print("=" * 75)
display(coef_df.head(10).style.format({
    'True Weight': '{:.2f}',
    'OLS Weight': '{:.3f}',
    'Ridge Weight': '{:.3f}',
    'Lasso Weight': '{:.3f}'
}))

n_zero_ols = np.sum(np.isclose(m_ols.coef_, 0.0, atol=1e-5))
n_zero_ridge = np.sum(np.isclose(m_ridge.coef_, 0.0, atol=1e-5))
n_zero_lasso = np.sum(np.isclose(m_lasso.coef_, 0.0, atol=1e-5))

print(f"\nSparsity Summary across 20 Features:")
print(f"  True Zero Features : {np.sum(true_beta == 0)} / 20")
print(f"  OLS Zero Weights   : {n_zero_ols} / 20 (Keeps all 20 noisy features!)")
print(f"  Ridge Zero Weights : {n_zero_ridge} / 20 (Shrinks weights, but eliminates zero features)")
print(f"  Lasso Zero Weights : {n_zero_lasso} / 20 (Successfully eliminates irrelevant noise!)")"""))

    # -------------------------------------------------------------------------
    # CHAPTER 8: ELASTIC NET
    # -------------------------------------------------------------------------
    cells.append(("markdown", r"""# Chapter 8: Elastic Net: Combining L1 and L2

While Lasso performs automatic feature selection, it suffers from two major limitations in real-world tabular data:
1. **The $p > n$ Bound**: Standard Lasso can select at most $n$ predictors before saturating, even if more informative features exist.
2. **Erratic Selection on Correlated Groups**: If a group of features are highly correlated (e.g., four sensors measuring engine temperature), Lasso tends to arbitrarily select **one** feature from the group and zero out the remaining three, resulting in high selection variance across different data splits.

### 8.1 Mathematical Formulation of Elastic Net

**Elastic Net** combines the $L_1$ and $L_2$ penalties into a single convex objective:

$$\hat{\boldsymbol{\beta}}_{\text{EN}} = \arg\min_{\boldsymbol{\beta}} \left[ \frac{1}{2n} \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2 + \alpha \left( \rho \|\boldsymbol{\beta}\|_1 + \frac{1 - \rho}{2} \|\boldsymbol{\beta}\|_2^2 \right) \right]$$

Where:
- $\alpha \ge 0$ controls the **overall penalty strength**.
- $\rho \in [0, 1]$ is the **`l1_ratio`**:
  - $\rho = 1.0 \implies$ Pure Lasso Regression.
  - $\rho = 0.0 \implies$ Pure Ridge Regression.
  - $0 < \rho < 1 \implies$ Elastic Net hybrid.

#### The Grouping Effect of Elastic Net:
The strictly convex $L_2$ quadratic term ensures that highly correlated features share coefficient weights (the "grouping effect"), while the $L_1$ term drives entirely irrelevant feature groups to zero.

Let us compare Ridge, Lasso, and Elastic Net on a dataset with correlated feature clusters."""))

    # -------------------------------------------------------------------------
    # CODE CELL: ELASTIC NET COMPARISON
    # -------------------------------------------------------------------------
    cells.append(("code", r"""# Generate dataset with a cluster of 3 strongly correlated predictors
n_en = 150
X_base_en = rng_sparse.normal(0, 1, size=(n_en, 1))
# 3 correlated features with identical true relationship (+4.0)
X_cluster = np.column_stack([
    X_base_en + rng_sparse.normal(0, 0.08, size=(n_en, 1)),
    X_base_en + rng_sparse.normal(0, 0.08, size=(n_en, 1)),
    X_base_en + rng_sparse.normal(0, 0.08, size=(n_en, 1))
])
# 5 pure noise features
X_noise_en = rng_sparse.normal(0, 1, size=(n_en, 5))
X_en = np.column_stack([X_cluster, X_noise_en])
y_en = 20.0 + 4.0 * X_base_en.ravel() + rng_sparse.normal(0, 0.8, size=n_en)

# Standardize
X_en_scaled = StandardScaler().fit_transform(X_en)

# Fit Ridge, Lasso, and ElasticNet
en_ridge = Ridge(alpha=10.0).fit(X_en_scaled, y_en)
en_lasso = Lasso(alpha=0.3, random_state=RANDOM_STATE).fit(X_en_scaled, y_en)
en_elastic = ElasticNet(alpha=0.3, l1_ratio=0.5, random_state=RANDOM_STATE).fit(X_en_scaled, y_en)

df_en_comp = pd.DataFrame({
    'Feature': ['x1 (Cluster)', 'x2 (Cluster)', 'x3 (Cluster)'] + [f'Noise x{j+4}' for j in range(5)],
    'Ridge Coef': en_ridge.coef_,
    'Lasso Coef': en_lasso.coef_,
    'Elastic Net (l1=0.5) Coef': en_elastic.coef_
})

print("The Grouping Effect: Ridge vs. Lasso vs. Elastic Net on Correlated Features:")
print("=" * 80)
display(df_en_comp.style.format({
    'Ridge Coef': '{:.3f}',
    'Lasso Coef': '{:.3f}',
    'Elastic Net (l1=0.5) Coef': '{:.3f}'
}))"""))

    return cells
