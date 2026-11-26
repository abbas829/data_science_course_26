"""
part03_matrix_algebra_and_scratch_class.py
Chapters 5 & 6 for Week 9 Day 61:
- Chapter 5: Multiple Linear Regression and Matrix Algebra
- Chapter 6: Implement Linear Regression from Scratch (Educational Class & Verification)
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 5 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 5: Multiple Linear Regression and Matrix Algebra

### 5.1 Intuitive Explanation
In real-world data science problems, an outcome is rarely driven by a single factor. House price depends on square footage, room count, bathroom count, age, and location simultaneously. Multiple linear regression extends bivariate regression by modeling the target as a linear combination of $p$ distinct features:

$$\\hat{y} = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_2 + \\dots + \\beta_p x_p$$

Writing summation signs across $n$ samples and $p$ features rapidly becomes unwieldy. By formulating regression in **matrix algebra**, we express the entire dataset, system of equations, and loss optimization in compact, computationally efficient vector expressions.

---

### 5.2 Mathematical Matrix Formulation
For a dataset of $n$ observations and $p$ features:
$$\\mathbf{y} = \\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}$$

Let us inspect the exact dimensional anatomy:
- **Target Vector $\\mathbf{y} \\in \\mathbb{R}^{n \\times 1}$**:
  $$\\mathbf{y} = \\begin{bmatrix} y_1 \\\\ y_2 \\\\ \\vdots \\\\ y_n \\end{bmatrix}$$
- **Design Matrix $\\mathbf{X} \\in \\mathbb{R}^{n \\times (p+1)}$**:
  To seamlessly absorb the intercept $\\beta_0$, we prepend a column of ones $\\mathbf{1}_n$:
  $$\\mathbf{X} = \\begin{bmatrix} 
  1 & x_{11} & x_{12} & \\cdots & x_{1p} \\\\
  1 & x_{21} & x_{22} & \\cdots & x_{2p} \\\\
  \\vdots & \\vdots & \\vdots & \\ddots & \\vdots \\\\
  1 & x_{n1} & x_{n2} & \\cdots & x_{np}
  \\end{bmatrix}$$
- **Parameter Vector $\\boldsymbol{\\beta} \\in \\mathbb{R}^{(p+1) \\times 1}$**:
  $$\\boldsymbol{\\beta} = \\begin{bmatrix} \\beta_0 \\\\ \\beta_1 \\\\ \\vdots \\\\ \\beta_p \\end{bmatrix}$$
- **Error Vector $\\boldsymbol{\\varepsilon} \\in \\mathbb{R}^{n \\times 1}$**:
  $$\\boldsymbol{\\varepsilon} = \\begin{bmatrix} \\varepsilon_1 \\\\ \\varepsilon_2 \\\\ \\vdots \\\\ \\varepsilon_n \\end{bmatrix}$$

---

### 5.3 Derivation of the Normal Equations in Matrix Form

The Residual Sum of Squares (RSS) objective in vector notation is the squared Euclidean norm of the residual vector $\\mathbf{e} = \\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}$:
$$J(\\boldsymbol{\\beta}) = \\|\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta}\\|_2^2 = (\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta})^T (\\mathbf{y} - \\mathbf{X}\\boldsymbol{\\beta})$$

Expanding the matrix multiplication:
$$J(\\boldsymbol{\\beta}) = \\mathbf{y}^T\\mathbf{y} - \\mathbf{y}^T\\mathbf{X}\\boldsymbol{\\beta} - \\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y} + \\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta}$$

Because the scalar quantity $(\\mathbf{y}^T\\mathbf{X}\\boldsymbol{\\beta})^T = \\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y}$, we combine the cross-terms:
$$J(\\boldsymbol{\\beta}) = \\mathbf{y}^T\\mathbf{y} - 2\\boldsymbol{\\beta}^T\\mathbf{X}^T\\mathbf{y} + \\boldsymbol{\\beta}^T(\\mathbf{X}^T\\mathbf{X})\\boldsymbol{\\beta}$$

We compute the gradient with respect to the vector $\\boldsymbol{\\beta}$ using standard vector calculus identities ($\\nabla_{\\mathbf{u}}(\\mathbf{u}^T\\mathbf{A}\\mathbf{u}) = 2\\mathbf{A}\\mathbf{u}$ for symmetric $\\mathbf{A}$):
$$\\nabla_{\\boldsymbol{\\beta}} J(\\boldsymbol{\\beta}) = -2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\boldsymbol{\\beta}$$

Setting the gradient to the zero vector $\\mathbf{0}$:
$$-2\\mathbf{X}^T\\mathbf{y} + 2\\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{0} \\implies \\mathbf{X}^T\\mathbf{X}\\hat{\\boldsymbol{\\beta}} = \\mathbf{X}^T\\mathbf{y}$$

This fundamental relationship is known as the **Normal Equations**.

When the design matrix $\\mathbf{X}$ has full column rank (i.e., $\\text{rank}(\\mathbf{X}) = p+1$, meaning no feature is an exact linear combination of others and $n > p$), the Grammian matrix $\\mathbf{X}^T\\mathbf{X} \\in \\mathbb{R}^{(p+1) \\times (p+1)}$ is strictly positive-definite and invertible:
$$\\hat{\\boldsymbol{\\beta}} = (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$$

---

### 5.4 Why Explicit Matrix Inversion Is Numerically Dangerous

While $(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T\\mathbf{y}$ is mathematically sublime on paper, **computing `np.linalg.inv(X.T @ X) @ X.T @ y` in code is considered a severe anti-pattern in numerical computing**.

Here is why:
1. **Condition Number Squaring**:
   The condition number $\\kappa(\\mathbf{A})$ measures how sensitive a linear system solution is to numerical rounding errors. A foundational linear algebra theorem states:
   $$\\kappa(\\mathbf{X}^T\\mathbf{X}) = (\\kappa(\\mathbf{X}))^2$$
   If $\\mathbf{X}$ has a moderate condition number of $10^7$ (common in multicollinear real-world data), $\\mathbf{X}^T\\mathbf{X}$ has a condition number of $10^{14}$! In 64-bit IEEE double precision (which has $\\approx 15-17$ significant decimal digits), forming $\\mathbf{X}^T\\mathbf{X}$ obliterates virtually all numerical precision.
2. **Computational Inefficiency**:
   Direct matrix multiplication $\\mathbf{X}^T\\mathbf{X}$ requires $\\mathcal{O}(n p^2)$ flops and inversion requires $\\mathcal{O}(p^3)$ flops.
3. **Singularity Under Collinearity**:
   If two features are perfectly collinear, $\\mathbf{X}^T\\mathbf{X}$ is singular, and `inv()` raises a fatal crash (`LinAlgError: Singular matrix`).
4. **The Robust Industrial Solution**:
   Professional libraries solve the least-squares problem directly on $\\mathbf{X}$ using **Singular Value Decomposition (SVD)** or **QR Factorization** via LAPACK routines (e.g., `dgelsd`), implemented in NumPy via `np.linalg.lstsq`. This operates directly on $\\mathbf{X}$ with condition number $\\kappa(\\mathbf{X})$, preserving precision and gracefully resolving rank deficiencies."""))

    # -------------------------------------------------------------------------
    # CHAPTER 5 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 5: Comparing OLS Solvers - lstsq vs inv vs scikit-learn
feature_cols = ['area_sqft', 'bedrooms', 'bathrooms', 'house_age', 'distance_to_city']
X_raw = df_housing[feature_cols].values
y_raw = df_housing['price'].values
n_obs = X_raw.shape[0]

# Prepend column of ones for intercept
X_design = np.column_stack([np.ones(n_obs), X_raw])

# 1. Naive Matrix Inversion: inv(X.T @ X) @ X.T @ y
beta_inv = np.linalg.inv(X_design.T @ X_design) @ (X_design.T @ y_raw)

# 2. Stable Least Squares: np.linalg.lstsq (SVD-based)
beta_lstsq, residuals, rank, s = np.linalg.lstsq(X_design, y_raw, rcond=None)

# 3. Production Scikit-Learn LinearRegression
sk_multi = LinearRegression(fit_intercept=True)
sk_multi.fit(X_raw, y_raw)
beta_sklearn = np.concatenate([[sk_multi.intercept_], sk_multi.coef_])

# Comparison table
labels = ['Intercept (b0)'] + [f'b_{col}' for col in feature_cols]
df_solver_comp = pd.DataFrame({
    'Parameter': labels,
    'Naive inv()': beta_inv,
    'Stable lstsq()': beta_lstsq,
    'Scikit-Learn': beta_sklearn,
    'True DGP Value': [TRUE_INTERCEPT, TRUE_BETA_AREA, TRUE_BETA_BEDS, TRUE_BETA_BATHS, TRUE_BETA_AGE, TRUE_BETA_DIST]
})

print("Multiple Linear Regression Solver Comparison:")
print(df_solver_comp.round(2).to_string(index=False))

# Assert agreement between lstsq and scikit-learn
assert np.allclose(beta_lstsq, beta_sklearn, rtol=1e-8, atol=1e-6), "Solver discrepancy detected!"
print("\\nVerification Passed: np.linalg.lstsq perfectly reproduces Scikit-Learn parameters.")
"""))

    cells.append(("code", """# Demonstration: Perfect Collinearity Breakdown
# Create a design matrix with a redundant predictor: col3 = 2 * col1 + 3 * col2
X_redundant = X_design.copy()
# Append perfectly collinear column: 2 * area_sqft + 5 * bedrooms
col_collinear = 2.0 * X_redundant[:, 1] + 5.0 * X_redundant[:, 2]
X_collinear = np.column_stack([X_redundant, col_collinear])

print(f"Collinear Matrix Shape: {X_collinear.shape}")
print(f"Matrix Column Rank   : {np.linalg.matrix_rank(X_collinear)} (Expected 6, but has 7 columns!)")

# 1. Attempt naive matrix inversion
try:
    XTX_inv = np.linalg.inv(X_collinear.T @ X_collinear)
    print("WARNING: inv() did not raise error, but results may be garbage due to ill-conditioning.")
except np.linalg.LinAlgError as e:
    print(f"SUCCESSFUL EXCEPTION: np.linalg.inv failed as expected: {e}")

# 2. Stable lstsq handles rank deficiency smoothly via Moore-Penrose pseudoinverse
beta_robust, _, rank_est, _ = np.linalg.lstsq(X_collinear, y_raw, rcond=None)
print(f"np.linalg.lstsq completed successfully! Estimated rank: {rank_est}")
print(f"Robust Beta Vector Length: {len(beta_robust)}")
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 6 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 6: Implement Linear Regression from Scratch

### 6.1 Requirements for an Educational Production-Grade Estimator
To solidify our theoretical understanding, we now construct a reusable, object-oriented linear regression class: `LinearRegressionScratch`.

Our implementation adheres to professional software engineering standards:
1. **API Consistency**: Adheres to the scikit-learn `fit(X, y)` and `predict(X)` protocol.
2. **Type Hints & Docstrings**: Comprehensive Python type annotations and detailed docstrings explaining arguments and algorithmic mechanics.
3. **Defensive Input Validation**:
   - Ensures inputs are convertible to numeric NumPy arrays.
   - Verifies 2D feature matrix and 1D target vector shapes.
   - Detects and rejects NaN or Infinite values.
   - Confirms that sample count $n$ meets or exceeds feature count $p$.
   - Guards against calling `predict()` before fitting.
4. **Numerical Stability**: Uses `np.linalg.lstsq` with SVD rather than `np.linalg.inv`.
5. **Configurable Intercept**: Supports optional `fit_intercept=True/False`.

Let us build and test the class."""))

    # -------------------------------------------------------------------------
    # CHAPTER 6 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 6: Educational LinearRegressionScratch Implementation
class LinearRegressionScratch:
    \"\"\"
    Ordinary Least Squares (OLS) Linear Regression implemented from scratch in NumPy.
    
    Solves the linear model y = X @ beta + epsilon by minimizing the Residual Sum of Squares (RSS)
    via Singular Value Decomposition (np.linalg.lstsq) for maximum numerical conditioning.
    
    Parameters
    ----------
    fit_intercept : bool, default=True
        Whether to calculate the intercept for this model. If False, the data
        is assumed to be already centered or have an explicit intercept column.
        
    Attributes
    ----------
    coef_ : np.ndarray of shape (n_features,)
        Estimated coefficients for the linear regression problem.
    intercept_ : float
        Independent term in the linear model. Set to 0.0 if fit_intercept=False.
    rank_ : int
        Effective rank of the design matrix X.
    singular_values_ : np.ndarray
        Singular values of the design matrix X.
    is_fitted_ : bool
        Flag indicating whether fit() has been executed.
    \"\"\"
    def __init__(self, fit_intercept: bool = True) -> None:
        self.fit_intercept: bool = fit_intercept
        self.coef_: Optional[np.ndarray] = None
        self.intercept_: float = 0.0
        self.rank_: Optional[int] = None
        self.singular_values_: Optional[np.ndarray] = None
        self.is_fitted_: bool = False

    def _validate_input(self, X: Any, y: Optional[Any] = None) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        \"\"\"Defensive validation of input arrays, types, shapes, and finiteness.\"\"\"
        try:
            X_arr = np.asarray(X, dtype=np.float64)
        except Exception as e:
            raise ValueError(f"X must be convertible to a numeric float array. Error: {e}")

        if X_arr.ndim == 1:
            # Reshape 1D array to (n_samples, 1)
            X_arr = X_arr.reshape(-1, 1)
        elif X_arr.ndim != 2:
            raise ValueError(f"X must be a 2D array, but got shape {X_arr.shape}")

        if not np.all(np.isfinite(X_arr)):
            raise ValueError("X contains NaN or Infinite values.")

        y_arr: Optional[np.ndarray] = None
        if y is not None:
            try:
                y_arr = np.asarray(y, dtype=np.float64)
            except Exception as e:
                raise ValueError(f"y must be convertible to a numeric float array. Error: {e}")

            if y_arr.ndim == 2 and y_arr.shape[1] == 1:
                y_arr = y_arr.ravel()
            elif y_arr.ndim != 1:
                raise ValueError(f"y must be a 1D array of shape (n_samples,), but got {y_arr.shape}")

            if not np.all(np.isfinite(y_arr)):
                raise ValueError("y contains NaN or Infinite values.")

            if X_arr.shape[0] != y_arr.shape[0]:
                raise ValueError(f"Sample count mismatch: X has {X_arr.shape[0]} rows, y has {y_arr.shape[0]} elements.")

            if X_arr.shape[0] < X_arr.shape[1]:
                warnings.warn(f"Underdetermined system: samples ({X_arr.shape[0]}) < features ({X_arr.shape[1]}).")

        return X_arr, y_arr

    def fit(self, X: Any, y: Any) -> 'LinearRegressionScratch':
        \"\"\"
        Fit linear model to training data using SVD least-squares.
        \"\"\"
        X_mat, y_vec = self._validate_input(X, y)
        n_samples, n_features = X_mat.shape

        if self.fit_intercept:
            # Prepend column of ones for the bias/intercept term
            ones = np.ones((n_samples, 1), dtype=np.float64)
            X_design = np.hstack([ones, X_mat])
        else:
            X_design = X_mat

        # Solve normal equations stably using LAPACK SVD via np.linalg.lstsq
        solution, residuals, rank, s = np.linalg.lstsq(X_design, y_vec, rcond=None)

        if self.fit_intercept:
            self.intercept_ = float(solution[0])
            self.coef_ = solution[1:]
        else:
            self.intercept_ = 0.0
            self.coef_ = solution

        self.rank_ = int(rank)
        self.singular_values_ = s
        self.is_fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        \"\"\"
        Predict target values using the linear model.
        \"\"\"
        if not self.is_fitted_:
            raise RuntimeError("LinearRegressionScratch is not fitted yet. Call 'fit' before 'predict'.")

        X_mat, _ = self._validate_input(X)
        if X_mat.shape[1] != len(self.coef_):
            raise ValueError(f"Feature count mismatch: model expected {len(self.coef_)} features, got {X_mat.shape[1]}.")

        return X_mat @ self.coef_ + self.intercept_

print("LinearRegressionScratch defined successfully.")
"""))

    cells.append(("code", """# Comprehensive Unit Tests for LinearRegressionScratch
print("Running Unit Test Suite for LinearRegressionScratch...")

# Test 1: Single Feature agreement with scikit-learn
scratch_1d = LinearRegressionScratch(fit_intercept=True)
scratch_1d.fit(x_data, y_data)
sk_1d = LinearRegression(fit_intercept=True).fit(x_data.reshape(-1, 1), y_data)

assert np.isclose(scratch_1d.intercept_, sk_1d.intercept_, atol=1e-6), "Test 1 Intercept Failed"
assert np.isclose(scratch_1d.coef_[0], sk_1d.coef_[0], atol=1e-6), "Test 1 Slope Failed"
print("  [PASS] Test 1: Single feature matches Scikit-Learn.")

# Test 2: Multiple Features agreement with scikit-learn
scratch_multi = LinearRegressionScratch(fit_intercept=True)
scratch_multi.fit(X_raw, y_raw)

assert np.isclose(scratch_multi.intercept_, sk_multi.intercept_, atol=1e-6), "Test 2 Intercept Failed"
assert np.allclose(scratch_multi.coef_, sk_multi.coef_, atol=1e-6), "Test 2 Coefs Failed"
print("  [PASS] Test 2: Multiple features match Scikit-Learn.")

# Test 3: Noiseless Parameter Recovery
X_clean = rng.normal(0, 1, size=(200, 3))
true_w = np.array([3.5, -2.1, 4.0])
true_b = 10.5
y_clean = X_clean @ true_w + true_b

clean_model = LinearRegressionScratch(fit_intercept=True).fit(X_clean, y_clean)
assert np.isclose(clean_model.intercept_, true_b, atol=1e-8), "Test 3 Intercept Recovery Failed"
assert np.allclose(clean_model.coef_, true_w, atol=1e-8), "Test 3 Weights Recovery Failed"
print("  [PASS] Test 3: Exact parameter recovery on noiseless data.")

# Test 4: Exception on Predict before Fit
unfitted_model = LinearRegressionScratch()
try:
    unfitted_model.predict(X_clean)
    assert False, "Should have raised RuntimeError"
except RuntimeError:
    print("  [PASS] Test 4: Correctly raised RuntimeError for predict before fit.")

# Test 5: Exception on Feature Dimension Mismatch
try:
    clean_model.predict(rng.normal(0, 1, size=(10, 5)))  # Expected 3 features
    assert False, "Should have raised ValueError"
except ValueError:
    print("  [PASS] Test 5: Correctly raised ValueError for feature count mismatch.")

# Test 6: Exception on NaN inputs
try:
    X_nan = X_clean.copy()
    X_nan[0, 0] = np.nan
    clean_model.fit(X_nan, y_clean)
    assert False, "Should have raised ValueError for NaN"
except ValueError:
    print("  [PASS] Test 6: Correctly rejected NaN input data.")

print("\\nALL 6 UNIT TESTS PASSED SUCCESSFULLY!")
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part03_matrix_algebra_and_scratch_class.py generated {len(c)} cells successfully.")
