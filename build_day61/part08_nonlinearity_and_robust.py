"""
part08_nonlinearity_and_robust.py
Chapters 14 & 15 for Week 9 Day 61:
- Chapter 14: Nonlinearity, Feature Transformations, and Interaction Effects
- Chapter 15: Heteroscedasticity, Robust Standard Errors (HC0-HC3), and WLS
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 14 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 14: Nonlinearity and Feature Transformations

### 14.1 Linearity in Parameters vs. Linearity in Variables
A frequent misconception among junior practitioners is that linear regression can model only straight-line relationships.

In mathematics, **linear regression requires linearity in the parameters $\\boldsymbol{\\beta}$, NOT in the input variables $\\mathbf{x}$**.

Consider the non-linear physical law:
$$y = \\beta_0 + \\beta_1 x + \\beta_2 x^2 + \\beta_3 \\log(z) + \\beta_4 (x \\cdot z) + \\varepsilon$$

By defining transformed basis features:
$$\\phi_1 = x, \\quad \\phi_2 = x^2, \\quad \\phi_3 = \\log(z), \\quad \\phi_4 = x \\cdot z$$
the model becomes:
$$y = \\beta_0 + \\beta_1 \\phi_1 + \\beta_2 \\phi_2 + \\beta_3 \\phi_3 + \\beta_4 \\phi_4 + \\varepsilon = \\boldsymbol{\\phi}^T \\boldsymbol{\\beta} + \\varepsilon$$
This is an exact linear model! It is estimated using standard OLS normal equations with zero modification.

---

### 14.2 Common Structural Transformations and Interpretations

1. **Polynomial Basis Expansions**:
   - Models accelerating or diminishing marginal returns (e.g., diminishing returns of square footage, or depreciation curves of age).
   - Higher powers ($x^3, x^4$) introduce explosive collinearity and wild Runge-phenomenon oscillations at boundary edges.
2. **Logarithmic Transformations**:
   - **Log-Level ($\\log(y) = \\beta_0 + \\beta_1 x$)**:
     $$\\frac{\\Delta y}{y} \\approx \\beta_1 \\Delta x \\implies \\text{A 1-unit increase in } x \\text{ yields } \\approx 100 \\times \\beta_1\\% \\text{ change in } y$$
   - **Level-Log ($y = \\beta_0 + \\beta_1 \\log(x)$)**:
     $$\\Delta y \\approx \\frac{\\beta_1}{100} (\\%\\Delta x) \\implies \\text{A } 1\\% \\text{ increase in } x \\text{ yields } \\approx 0.01 \\times \\beta_1 \\text{ unit change in } y$$
   - **Log-Log ($\\log(y) = \\beta_0 + \\beta_1 \\log(x)$)**:
     $$\\beta_1 = \\frac{\\%\\Delta y}{\\%\\Delta x} \\implies \\beta_1 \\text{ represents pure constant elasticity}$$
3. **Interaction Terms ($x_1 \\cdot x_2$)**:
   - Captures synergy or moderation: the effect of $x_1$ on $y$ depends on the level of $x_2$:
     $$\\frac{\\partial \\mathbb{E}[y \\mid \\mathbf{x}]}{\\partial x_1} = \\beta_1 + \\beta_3 x_2$$

---

### 14.3 Cross-Validation for Polynomial Model Selection (Preventing Overfitting)
When choosing the polynomial degree $d$, **never evaluate candidate degrees on the final test set**. 

We utilize $K$-fold cross-validation on the development set to identify the optimal bias-variance equilibrium."""))

    # -------------------------------------------------------------------------
    # CHAPTER 14 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 14: Non-linear Simulation and Polynomial Order Selection via Cross-Validation
# Generate a non-linear dataset: true quadratic relationship
n_poly = 150
x_poly = rng.uniform(-3.0, 3.0, size=n_poly)
# True DGP: y = 2.0 - 1.5 * x + 0.8 * x^2 + noise
y_poly = 2.0 - 1.5 * x_poly + 0.8 * (x_poly ** 2) + rng.normal(0, 0.7, size=n_poly)

# Split into development and untouched holdout set
X_poly_dev, X_poly_test, y_poly_dev, y_poly_test = train_test_split(
    x_poly.reshape(-1, 1), y_poly, test_size=0.25, random_state=RANDOM_STATE
)

# Test candidate degrees from 1 to 10 using 5-Fold Cross-Validation on DEV set only
candidate_degrees = list(range(1, 11))
cv_train_scores: List[float] = []
cv_val_scores: List[float] = []

kf = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

for deg in candidate_degrees:
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=deg, include_bias=False)),
        ('scaler', StandardScaler()),
        ('reg', LinearRegression())
    ])
    cv_res = cross_validate(
        pipe, X_poly_dev, y_poly_dev,
        cv=kf, scoring='neg_mean_squared_error',
        return_train_score=True
    )
    cv_train_scores.append(float(-np.mean(cv_res['train_score'])))
    cv_val_scores.append(float(-np.mean(cv_res['test_score'])))

df_poly_cv = pd.DataFrame({
    'Degree': candidate_degrees,
    'Train CV MSE': cv_train_scores,
    'Val CV MSE': cv_val_scores
})

best_degree = candidate_degrees[np.argmin(cv_val_scores)]
print("Polynomial Degree Cross-Validation Results (Dev Set):")
print(df_poly_cv.round(4).to_string(index=False))
print(f"\\nOptimal Polynomial Degree Selected by Validation CV: Degree {best_degree}")
assert best_degree == 2, f"Expected Degree 2 to win for quadratic DGP, got {best_degree}"
"""))

    cells.append(("code", """# Figure 16: Bias-Variance Tradeoff across Polynomial Degrees
plt.figure(figsize=(8, 5))
plt.plot(candidate_degrees, cv_train_scores, marker='o', label="Train MSE (Underfitting -> Overfitting)")
plt.plot(candidate_degrees, cv_val_scores, marker='s', label="Validation MSE (U-shape curve)")
plt.axvline(best_degree, linestyle="--", label=f"Optimal Degree = {best_degree}")
plt.title("Figure 16: Bias-Variance Curve across Polynomial Complexity")
plt.xlabel("Polynomial Degree")
plt.ylabel("Mean Squared Error (MSE)")
plt.yscale("log")
plt.legend()
plt.grid(True)
plt.show()
"""))

    # -------------------------------------------------------------------------
    # CHAPTER 15 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 15: Heteroscedasticity and Robust Alternatives

### 15.1 The Impact of Heteroscedasticity on OLS
When the error variance depends on the features ($\\text{Var}(\\varepsilon_i \\mid \\mathbf{x}_i) = \\sigma_i^2 \\neq \\text{const}$), the data is **heteroscedastic**.

**What Breaks, and What Survives?**
1. **Unbiasedness Survives**:
   $$\\mathbb{E}[\\hat{\\boldsymbol{\\beta}} \\mid \\mathbf{X}] = \\boldsymbol{\\beta}^*$$
   OLS point estimates remain completely unbiased and consistent! Heteroscedasticity does not introduce parameter bias.
2. **Gauss-Markov Optimality Breaks**:
   OLS is no longer the Best (minimum variance) linear estimator.
3. **Classical Standard Errors Break**:
   The conventional OLS variance formula $\\widehat{\\text{Var}}(\\hat{\\boldsymbol{\\beta}}) = \\hat{\\sigma}^2 (\\mathbf{X}^T\\mathbf{X})^{-1}$ is mathematically invalid because it assumes $\\boldsymbol{\\Sigma} = \\sigma^2 \\mathbf{I}$. Typically, conventional standard errors are substantially underestimated, resulting in spuriously small $p$-values and overconfident conclusions.

---

### 15.2 Heteroscedasticity-Consistent (HC) Robust Standard Errors
Halbert White (1980) derived an asymptotic "sandwich estimator" that yields asymptotically valid standard errors **without requiring knowledge of the specific form of heteroscedasticity**:

$$\\widehat{\\text{Var}}_{HC}(\\hat{\\boldsymbol{\\beta}}) = (\\mathbf{X}^T\\mathbf{X})^{-1} \\Big( \\mathbf{X}^T \\hat{\\boldsymbol{\\Omega}} \\mathbf{X} \\Big) (\\mathbf{X}^T\\mathbf{X})^{-1}$$
where $\\hat{\\boldsymbol{\\Omega}} = \\text{diag}(\\omega_1, \\dots, \\omega_n)$ is a diagonal matrix of squared residual adjustments:
- **HC0 (White 1980)**: $\\omega_i = e_i^2$. Asymptotically valid, but biased downward in small samples ($n < 250$).
- **HC1 (MacKinnon & White 1985)**: $\\omega_i = \\frac{n}{n - p - 1} e_i^2$. Degrees-of-freedom correction.
- **HC3 (Davidson & MacKinnon 1993)**: $\\omega_i = \\frac{e_i^2}{(1 - h_{ii})^2}$. Jackknife-based approximation that heavily downweights high-leverage points. **Recommended standard in modern econometric and statistical practice**.

> **Crucial Insight**: Robust standard errors alter the **standard errors, confidence intervals, and $t$-statistics** of your coefficients. They **DO NOT alter the fitted coefficients $\\hat{\\boldsymbol{\\beta}}$**!

---

### 15.3 Weighted Least Squares (WLS) and Robust Loss
- **Weighted Least Squares (WLS)**: If the functional form of heteroscedasticity is known (e.g., variance proportional to property size $\\sigma_i^2 = \\sigma^2 x_i$), we can weight each sample by $w_i = 1 / \\sigma_i^2$. WLS transforms the data to restore homoscedasticity, producing new point estimates that achieve Gauss-Markov minimum variance.
- **Robust Loss (Huber Regressor)**: When the dataset contains heavy tails and extreme target outliers, Huber regression replaces squared loss with Huber loss ($L_\\delta(e) = \\frac{1}{2}e^2$ for $|e| \\le \\delta$, and $\\delta(|e| - \\frac{1}{2}\\delta)$ for $|e| > \\delta$), conferring resistance to vertical outliers."""))

    # -------------------------------------------------------------------------
    # CHAPTER 15 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 15: Simulating Heteroscedasticity and Comparing Standard Errors
# Generate heteroscedastic data: error standard deviation grows linearly with predictor x
n_het = 250
x_het = rng.uniform(10.0, 100.0, size=n_het)
true_het_slope = 4.5
true_het_intercept = 50.0

# Heteroscedastic variance: sigma_i = 0.5 * x_i
sigma_i = 0.45 * x_het
noise_het = rng.normal(0, sigma_i)
y_het = true_het_intercept + true_het_slope * x_het + noise_het

X_het_des = np.column_stack([np.ones(n_het), x_het])

# Analytical OLS solution
beta_het_ols, _, _, _ = np.linalg.lstsq(X_het_des, y_het, rcond=None)
resids_het = y_het - (X_het_des @ beta_het_ols)

# 1. Classical (Homoscedastic) Standard Errors: sigma_hat^2 * (X^T X)^(-1)
dof_het = n_het - 2
sigma_hat_sq = np.sum(resids_het ** 2) / dof_het
XTX_inv = np.linalg.inv(X_het_des.T @ X_het_des)
se_classical = np.sqrt(np.diag(sigma_hat_sq * XTX_inv))

# 2. White HC0 Robust Standard Errors: (X^T X)^(-1) [X^T diag(e^2) X] (X^T X)^(-1)
meat_hc0 = X_het_des.T @ np.diag(resids_het ** 2) @ X_het_des
se_hc0 = np.sqrt(np.diag(XTX_inv @ meat_hc0 @ XTX_inv))

# 3. MacKinnon-White HC3 Robust Standard Errors: e_i^2 / (1 - h_ii)^2
Q_het, _ = np.linalg.qr(X_het_des)
h_ii_het = np.sum(Q_het ** 2, axis=1)
omega_hc3 = (resids_het ** 2) / ((1.0 - h_ii_het) ** 2)
meat_hc3 = X_het_des.T @ np.diag(omega_hc3) @ X_het_des
se_hc3 = np.sqrt(np.diag(XTX_inv @ meat_hc3 @ XTX_inv))

df_het_comp = pd.DataFrame({
    'Parameter': ['Intercept (b0)', 'Slope (b1)'],
    'OLS Estimate': beta_het_ols,
    'Classical SE': se_classical,
    'White HC0 SE': se_hc0,
    'Robust HC3 SE': se_hc3,
    'SE Difference (%)': ((se_hc3 - se_classical) / se_classical) * 100.0
})

print("Heteroscedasticity Standard Error Comparison Table:")
print(df_het_comp.round(4).to_string(index=False))
print("\\nObservation: Classical SE severely underestimates slope uncertainty under heteroscedasticity!")
"""))

    cells.append(("code", """# Figure 17: Heteroscedastic Scatter Showing Expanding Variance Envelope
plt.figure(figsize=(8, 5))
plt.scatter(x_het, y_het, alpha=0.5, label="Observed Heteroscedastic Samples")
x_het_grid = np.linspace(10, 100, 200)
plt.plot(x_het_grid, beta_het_ols[0] + beta_het_ols[1] * x_het_grid, linewidth=2.5, label="Fitted OLS Regression")
# Show expanding theoretical 95% noise bounds (+/- 1.96 * sigma_i)
plt.plot(x_het_grid, true_het_intercept + true_het_slope * x_het_grid + 1.96 * (0.45 * x_het_grid), linestyle=":", label="Upper 95% Noise Bound")
plt.plot(x_het_grid, true_het_intercept + true_het_slope * x_het_grid - 1.96 * (0.45 * x_het_grid), linestyle=":", label="Lower 95% Noise Bound")
plt.title("Figure 17: Heteroscedastic Dataset with Expanding Error Dispersion")
plt.xlabel("Predictor x")
plt.ylabel("Outcome y")
plt.legend()
plt.grid(True)
plt.show()
"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part08_nonlinearity_and_robust.py generated {len(c)} cells successfully.")
