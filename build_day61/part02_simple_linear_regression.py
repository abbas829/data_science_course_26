"""
part02_simple_linear_regression.py
Chapters 3 & 4 for Week 9 Day 61:
- Chapter 3: Simple Linear Regression: Mathematics, OLS Derivations, and Verification
- Chapter 4: Residuals and the Ordinary Least Squares (OLS) Loss Objective
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 3 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 3: Simple Linear Regression

### 3.1 Intuitive Explanation
In simple linear regression, we seek to understand and quantify how a single explanatory variable $x$ (e.g., living area in square feet) relates to a continuous outcome $y$ (e.g., house price). 

Geometrically, we model this relationship as a straight line across a two-dimensional Cartesian plane. Because real-world observations do not fall perfectly along any line due to unmeasured factors and random variation, the regression line represents the **conditional expectation**: the expected average target value at any given value of $x$.

$$\\mathbb{E}[y \\mid x] = \\beta_0 + \\beta_1 x$$

For any individual sample $i$, the model is expressed as:
$$y_i = \\beta_0 + \\beta_1 x_i + \\varepsilon_i$$
where $\\varepsilon_i$ is the unobserved statistical error. Our estimated prediction is:
$$\\hat{y}_i = \\hat{\\beta}_0 + \\hat{\\beta}_1 x_i$$

### 3.2 Mathematical Definitions
- $x_i \\in \\mathbb{R}$: The predictor (independent variable / covariate / regressor) for observation $i$.
- $y_i \\in \\mathbb{R}$: The observed continuous target (dependent variable / regressand).
- $\\hat{y}_i \\in \\mathbb{R}$: The fitted value (model point prediction) corresponding to $x_i$.
- $\\beta_0 \\in \\mathbb{R}$: The **intercept**. It represents the expected value of $y$ when $x = 0$. (Note: When $x=0$ is outside the physically plausible support of the data, $\\beta_0$ serves purely as an essential mathematical anchor for the line).
- $\\beta_1 \\in \\mathbb{R}$: The **slope**. It represents the expected marginal change in $y$ associated with a one-unit increase in $x$:
  $$\\beta_1 = \\frac{\\partial \\mathbb{E}[y \\mid x]}{\\partial x}$$

---

### 3.3 Analytical Derivation of the OLS Estimators

The Ordinary Least Squares (OLS) criterion seeks parameter values $(\\hat{\\beta}_0, \\hat{\\beta}_1)$ that minimize the sum of squared vertical residuals:
$$S(\\beta_0, \\beta_1) = \\sum_{i=1}^n (y_i - \\hat{y}_i)^2 = \\sum_{i=1}^n \\big(y_i - (\\beta_0 + \\beta_1 x_i)\\big)^2$$

Because $S(\\beta_0, \\beta_1)$ is a strictly convex quadratic function of $(\\beta_0, \\beta_1)$, its global minimum occurs where both first-order partial derivatives vanish simultaneously.

#### Step 1: Derivative with respect to the intercept $\\beta_0$
$$\\frac{\\partial S}{\\partial \\beta_0} = -2 \\sum_{i=1}^n \\big(y_i - \\beta_0 - \\beta_1 x_i\\big) = 0$$
Dividing by $-2$ and distributing the summation:
$$\\sum_{i=1}^n y_i - n\\beta_0 - \\beta_1 \\sum_{i=1}^n x_i = 0$$
Dividing through by the sample size $n$ and recognizing sample means $\\bar{y} = \\frac{1}{n}\\sum y_i$ and $\\bar{x} = \\frac{1}{n}\\sum x_i$:
$$\\bar{y} - \\beta_0 - \\beta_1 \\bar{x} = 0 \\implies \\hat{\\beta}_0 = \\bar{y} - \\hat{\\beta}_1 \\bar{x}$$

> **Key Geometric Insight**: The OLS regression line is guaranteed to pass exactly through the centroid of the data $(\\bar{x}, \\bar{y})$.

#### Step 2: Derivative with respect to the slope $\\beta_1$
$$\\frac{\\partial S}{\\partial \\beta_1} = -2 \\sum_{i=1}^n x_i \\big(y_i - \\beta_0 - \\beta_1 x_i\\big) = 0$$
Dividing by $-2$ and substituting the expression for $\\hat{\\beta}_0 = \\bar{y} - \\beta_1 \\bar{x}$:
$$\\sum_{i=1}^n x_i \\big(y_i - (\\bar{y} - \\beta_1 \\bar{x}) - \\beta_1 x_i\\big) = 0$$
$$\\sum_{i=1}^n x_i \\big((y_i - \\bar{y}) - \\beta_1 (x_i - \\bar{x})\\big) = 0$$
$$\\sum_{i=1}^n x_i (y_i - \\bar{y}) = \\beta_1 \\sum_{i=1}^n x_i (x_i - \\bar{x})$$

By algebraic identity, $\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y}) = \\sum_{i=1}^n x_i (y_i - \\bar{y})$ and $\\sum_{i=1}^n (x_i - \\bar{x})^2 = \\sum_{i=1}^n x_i (x_i - \\bar{x})$. Thus:
$$\\hat{\\beta}_1 = \\frac{\\sum_{i=1}^n (x_i - \\bar{x})(y_i - \\bar{y})}{\\sum_{i=1}^n (x_i - \\bar{x})^2} = \\frac{\\widehat{\\text{Cov}}(x, y)}{\\widehat{\\text{Var}}(x)}$$

Let us implement these exact analytical formulas in NumPy and verify them against scikit-learn."""))

    # -------------------------------------------------------------------------
    # CHAPTER 3 CODE CELL
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 3: Manual OLS vs Scikit-Learn Verification
# Extract features from our synthetic real estate dataset
x_data = df_housing['area_sqft'].values
y_data = df_housing['price'].values
n = len(x_data)

# 1. Manual computation using exact OLS formulas
x_mean = np.mean(x_data)
y_mean = np.mean(y_data)

# Vectorized covariance and variance sums
numerator = np.sum((x_data - x_mean) * (y_data - y_mean))
denominator = np.sum((x_data - x_mean) ** 2)

beta_1_manual = numerator / denominator
beta_0_manual = y_mean - beta_1_manual * x_mean

# 2. Reference computation using Scikit-Learn LinearRegression
sklearn_reg = LinearRegression(fit_intercept=True)
sklearn_reg.fit(x_data.reshape(-1, 1), y_data)

beta_1_sklearn = float(sklearn_reg.coef_[0])
beta_0_sklearn = float(sklearn_reg.intercept_)

# 3. Precision verification via assertions
print("=== SIMPLE LINEAR REGRESSION PARAMETER ESTIMATES ===")
print(f"Manual Formula   : Intercept = {beta_0_manual:12.4f}, Slope = {beta_1_manual:10.4f}")
print(f"Scikit-Learn     : Intercept = {beta_0_sklearn:12.4f}, Slope = {beta_1_sklearn:10.4f}")
print(f"Absolute Diff    : Intercept = {abs(beta_0_manual - beta_0_sklearn):12.2e}, Slope = {abs(beta_1_manual - beta_1_sklearn):10.2e}")

# Assert exact numerical equivalence within floating-point tolerance
assert np.isclose(beta_1_manual, beta_1_sklearn, rtol=1e-10, atol=1e-8), "Slope mismatch!"
assert np.isclose(beta_0_manual, beta_0_sklearn, rtol=1e-10, atol=1e-8), "Intercept mismatch!"
print("\\nAssertion Passed: Manual NumPy analytical OLS matches Scikit-Learn to numerical precision!")
"""))

    cells.append(("markdown", """### 3.4 Geometric Interpretation: Vertical Residuals vs. Orthogonal Distance

A fundamental question often asked by researchers is: **Why does Ordinary Least Squares minimize vertical squared errors rather than perpendicular (orthogonal) Euclidean distances?**

```
Vertical Residual (OLS):                  Orthogonal Residual (Deming / TLS):
          y                                         y
          |       * (x_i, y_i)                      |       * (x_i, y_i)
          |       |                                 |      / 
          |       |  e_i (vertical)                 |     /  d_i (perpendicular)
          |       v                                 |    v
          |-------\\--------- line                   |---/------------- line
          |        \\                                |  /
          +------------ x                           +------------ x
```

1. **The Purpose of Prediction**: In regression, our goal is to predict an uncertain, stochastic random variable $y$ conditional on an observed predictor $x$. We assume that $x$ is measured without error or is conditioned upon. Therefore, all uncertainty and forecasting error resides strictly in the **vertical dimension** $y - \\hat{y}$.
2. **Orthogonal Regression (Total Least Squares / Deming Regression)**: Minimizing perpendicular distances treats $x$ and $y$ symmetrically. This is appropriate when both $x$ and $y$ are physical quantities subject to measurement noise with identical units.
3. **Scale Sensitivity**: Orthogonal distances depend entirely on arbitrary units of measurement. Changing $y$ from dollars to thousands of dollars rotates the perpendicular projection, changing the fitted line! In contrast, OLS is scale-equivariant: multiplying $y$ by a constant $c$ simply scales $\\hat{\\beta}_0$ and $\\hat{\\beta}_1$ by $c$ without altering the underlying model."""))

    # -------------------------------------------------------------------------
    # CHAPTER 4 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 4: Residuals and the Ordinary Least Squares Objective

### 4.1 Residual Metrics: Definitions and Relationships
Once parameters are estimated, we evaluate how closely the model fits the training observations:

1. **Residual ($e_i$)**: The observed minus fitted value for sample $i$:
   $$e_i = y_i - \\hat{y}_i = y_i - (\\hat{\\beta}_0 + \\hat{\\beta}_1 x_i)$$
   Residuals can be positive (underprediction) or negative (overprediction).
2. **Squared Residual ($e_i^2$)**: The squared deviation $(y_i - \\hat{y}_i)^2$, penalizing errors quadratically.
3. **Residual Sum of Squares (RSS)**:
   $$\\text{RSS} = \\sum_{i=1}^n e_i^2 = \\sum_{i=1}^n (y_i - \\hat{y}_i)^2 = \\|\\mathbf{y} - \\hat{\\mathbf{y}}\\|_2^2$$
4. **Mean Squared Error (MSE)**:
   $$\\text{MSE} = \\frac{1}{n} \\text{RSS} = \\frac{1}{n} \\sum_{i=1}^n (y_i - \\hat{y}_i)^2$$
5. **Root Mean Squared Error (RMSE)**:
   $$\\text{RMSE} = \\sqrt{\\text{MSE}} = \\sqrt{\\frac{1}{n} \\sum_{i=1}^n (y_i - \\hat{y}_i)^2}$$
   RMSE restores the error metric to the original target units (e.g., dollars).

---

### 4.2 The Loss Surface: Convexity and Candidate Lines
To demonstrate that the OLS solution uniquely minimizes the Residual Sum of Squares, we evaluate several candidate lines:
- **Candidate 1 (Optimal OLS Line)**: Slope = $\\hat{\\beta}_1$, Intercept = $\\hat{\\beta}_0$.
- **Candidate 2 (High Slope)**: Slope = $1.25 \\times \\hat{\\beta}_1$, Intercept = $\\hat{\\beta}_0$.
- **Candidate 3 (Low Slope)**: Slope = $0.75 \\times \\hat{\\beta}_1$, Intercept = $\\hat{\\beta}_0$.
- **Candidate 4 (Shifted Intercept)**: Slope = $\\hat{\\beta}_1$, Intercept = $\\hat{\\beta}_0 + 50{,}000$.

Let us compute the RSS for each candidate and plot the parabolic loss profile as the slope varies around the optimal value."""))

    # -------------------------------------------------------------------------
    # CHAPTER 4 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 4: Comparing Candidate Regression Lines by RSS
def compute_rss(x: np.ndarray, y: np.ndarray, b0: float, b1: float) -> float:
    \"\"\"Compute Residual Sum of Squares (RSS) for given intercept and slope.\"\"\"
    y_pred = b0 + b1 * x
    residuals = y - y_pred
    return float(np.sum(residuals ** 2))

# Candidate specifications
candidates = [
    ("Candidate 1 (Optimal OLS)", beta_0_manual, beta_1_manual),
    ("Candidate 2 (+25% Slope)", beta_0_manual, beta_1_manual * 1.25),
    ("Candidate 3 (-25% Slope)", beta_0_manual, beta_1_manual * 0.75),
    ("Candidate 4 (+$50k Intercept)", beta_0_manual + 50000.0, beta_1_manual),
]

results_rss = []
for name, b0, b1 in candidates:
    rss_val = compute_rss(x_data, y_data, b0, b1)
    mse_val = rss_val / n
    rmse_val = np.sqrt(mse_val)
    results_rss.append({
        "Model": name,
        "Intercept (b0)": b0,
        "Slope (b1)": b1,
        "RSS ($^2)": rss_val,
        "MSE ($^2)": mse_val,
        "RMSE ($)": rmse_val
    })

df_candidates = pd.DataFrame(results_rss)
print("Candidate Comparison Table (Demonstrating OLS Minimization):")
print(df_candidates.to_string(index=False))

# Assert that OLS yields the strictly lowest RSS among all candidates
ols_rss = df_candidates.loc[0, "RSS ($^2)"]
for other_rss in df_candidates.loc[1:, "RSS ($^2)"]:
    assert ols_rss < other_rss, "OLS did not minimize RSS!"
print("\\nVerification Passed: OLS strictly achieves the minimum RSS.")
"""))

    cells.append(("code", """# Figure 5: Parabolic RSS Loss Curve varying the slope beta_1
slope_grid = np.linspace(beta_1_manual * 0.5, beta_1_manual * 1.5, 100)
rss_profile = [compute_rss(x_data, y_data, beta_0_manual, s) for s in slope_grid]

plt.figure(figsize=(8, 5))
plt.plot(slope_grid, rss_profile, linewidth=2.5, label="RSS(beta_1)")
plt.axvline(beta_1_manual, linestyle="--", label=f"Optimal OLS Slope = {beta_1_manual:.2f}")
plt.scatter([beta_1_manual], [ols_rss], s=80, zorder=5, label=f"Global Minimum RSS = {ols_rss:.2e}")
plt.title("Figure 5: Convex RSS Loss Profile as Slope beta_1 Varies")
plt.xlabel("Candidate Slope beta_1 ($ / sq.ft.)")
plt.ylabel("Residual Sum of Squares (RSS)")
plt.legend()
plt.grid(True)
plt.show()
"""))

    cells.append(("markdown", """### 4.3 Squared-Error vs. Absolute-Error Loss: Sensitivity to Outliers

The choice of loss function fundamentally alters the behavior of a model:
- **Squared-Error Loss ($L_2$)**: $L(y, \\hat{y}) = (y - \\hat{y})^2$.
  - Mathematical Property: Strictly convex, everywhere differentiable, yields closed-form linear normal equations.
  - Statistical Target: Predicts the **conditional mean** $\\mathbb{E}[y \\mid x]$.
  - Vulnerability: Heavily penalizes large deviations because error is squared. A residual of size $10$ incurs a penalty of $100$, whereas two residuals of size $5$ incur a combined penalty of $50$. Consequently, an extreme outlier exerts tremendous leverage, dragging the fitted line toward itself.
- **Absolute-Error Loss ($L_1$)**: $L(y, \\hat{y}) = |y - \\hat{y}|$.
  - Mathematical Property: Convex, non-differentiable at zero (requires subgradient or linear programming).
  - Statistical Target: Predicts the **conditional median** $\\text{Med}(y \\mid x)$.
  - Robustness: Errors scale linearly with distance. Extreme outliers do not exert unbounded pull on the fitted line.

```
Residual (e):      0    1     2     5      10      20
L2 Loss (e^2):     0    1     4    25     100     400  <-- Quadratic explosion
L1 Loss (|e|):     0    1     2     5      10      20  <-- Linear penalty
```

In Chapter 13, we will formalize leverage, studentized residuals, and Cook's distance to rigorously identify and diagnose high-influence data points."""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part02_simple_linear_regression.py generated {len(c)} cells successfully.")
