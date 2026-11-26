"""
part05_interpretation_and_assumptions.py
Chapters 8 & 9 for Week 9 Day 61:
- Chapter 8: Multiple Regression and Rigorous Coefficient Interpretation
- Chapter 9: The 7 Classical Assumptions of Ordinary Least Squares
"""

def get_cells():
    cells = []

    # -------------------------------------------------------------------------
    # CHAPTER 8 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 8: Multiple Regression and Coefficient Interpretation

### 8.1 The Meaning of "Holding Other Predictors Constant" (*Ceteris Paribus*)
In a multiple linear regression model:
$$\\hat{y} = \\hat{\\beta}_0 + \\hat{\\beta}_1 x_1 + \\hat{\\beta}_2 x_2 + \\dots + \\hat{\\beta}_p x_p$$

The partial regression coefficient $\\hat{\\beta}_j$ represents:
$$\\hat{\\beta}_j = \\frac{\\partial \\mathbb{E}[y \\mid x_1, \\dots, x_p]}{\\partial x_j}$$
It is the expected change in the target $y$ when predictor $x_j$ increases by one physical unit, **holding all other included predictors constant** (*ceteris paribus*).

#### Why Coefficients Change Between Simple and Multiple Models:
When we regressed `price` solely on `area_sqft` in Chapter 3, the estimated slope was $\\approx \\$186.70$ per sq.ft.
When we include `bedrooms`, `bathrooms`, `house_age`, and `distance_to_city`, the estimated slope drops to $\\approx \\$175.20$ per sq.ft.

Why does this happen?
The mathematical theorem of **Omitted Variable Bias** governs this shift. In a model with two correlated regressors $x_1$ and $x_2$:
$$\\hat{\\beta}_{1, \\text{simple}} = \\hat{\\beta}_{1, \\text{multiple}} + \\hat{\\beta}_{2, \\text{multiple}} \\cdot \\frac{\\widehat{\\text{Cov}}(x_1, x_2)}{\\widehat{\\text{Var}}(x_1)}$$

In simple regression, `area_sqft` acts as a proxy for the omitted variables with which it is positively correlated (larger houses tend to have more bedrooms and bathrooms). Consequently, the simple slope absorbed the auxiliary value of those extra rooms. The multiple regression model isolates the partial effect of square footage *net of room counts*.

---

### 8.2 Real-World Interpretation of the Housing Model
Let us fit multiple linear regression on our synthetic housing dataset and interpret every parameter systematically."""))

    # -------------------------------------------------------------------------
    # CHAPTER 8 CODE CELLS
    # -------------------------------------------------------------------------
    cells.append(("code", """# Chapter 8: Fitting Full Multiple Regression and Inspecting Partial Coefficients
ols_full = LinearRegression(fit_intercept=True)
ols_full.fit(X_raw, y_raw)

# Assemble comprehensive coefficient interpretation table
coef_table = []
coef_table.append({
    'Parameter': 'Intercept (b0)',
    'Estimate': ols_full.intercept_,
    'DGP Truth': TRUE_INTERCEPT,
    'Units': 'USD ($)',
    'Interpretation': 'Baseline property price when all features equal zero (pure mathematical constant).'
})

feature_descriptions = [
    ('area_sqft', TRUE_BETA_AREA, '$/sq.ft.', 'Expected price increase per 1 sq.ft. of living area, holding rooms, age, distance constant.'),
    ('bedrooms', TRUE_BETA_BEDS, '$/bedroom', 'Expected price increase per additional bedroom, holding area, baths, age, distance constant.'),
    ('bathrooms', TRUE_BETA_BATHS, '$/bathroom', 'Expected price increase per additional bathroom, holding area, beds, age, distance constant.'),
    ('house_age', TRUE_BETA_AGE, '$/year', 'Expected price depreciation per additional year of property age, holding other factors constant.'),
    ('distance_to_city', TRUE_BETA_DIST, '$/mile', 'Expected price discount per additional mile from city center, holding other factors constant.')
]

for idx, (col, true_val, unit, interp) in enumerate(feature_descriptions):
    coef_table.append({
        'Parameter': f'Slope (b_{col})',
        'Estimate': ols_full.coef_[idx],
        'DGP Truth': true_val,
        'Units': unit,
        'Interpretation': interp
    })

df_interpret = pd.DataFrame(coef_table)
print("Multiple Regression Parameter Estimates and Interpretations:")
print(df_interpret[['Parameter', 'Estimate', 'DGP Truth', 'Units']].to_string(index=False))
print("\\nDetailed Interpretations:")
for _, row in df_interpret.iterrows():
    print(f"- {row['Parameter']}: {row['Estimate']:+,.2f} {row['Units']} | {row['Interpretation']}")
"""))

    cells.append(("markdown", """### 8.3 Important Interpretative Caveats

1. **Physical Plausibility of the Intercept**:
   The intercept $\\hat{\\beta}_0 \\approx \\$65{,}000$ represents a property with $0$ sq.ft., $0$ bedrooms, $0$ bathrooms, $0$ years of age, and located $0$ miles from the city center. Such a property does not physically exist. Thus, $\\hat{\\beta}_0$ is a mathematical anchor that positions the regression hyperplane in coordinate space—not a real-world appraisal of an empty plot.
2. **Correlated Predictors and Coefficient Instability**:
   When predictors are correlated (e.g., bedrooms and square footage), interpreting them as independent levers is dangerous. You cannot easily add a bedroom without also altering square footage.
3. **Statistical Association is Not Causal Policy**:
   A slope of $-\\$3{,}200$ per mile does not imply that physically towing a house one mile closer to the city will increase its market value by $\\$3{,}200$. Regression quantifies observational conditional distributions, not the outcome of physical counterfactual interventions."""))

    # -------------------------------------------------------------------------
    # CHAPTER 9 MARKDOWN
    # -------------------------------------------------------------------------
    cells.append(("markdown", """# Chapter 9: Regression Assumptions

### 9.1 The 7 Classical Assumptions of Ordinary Least Squares
The **Gauss-Markov Theorem** proves that under specific conditions, the Ordinary Least Squares estimator is **BLUE**: **B**est **L**inear **U**nbiased **E**stimator (it possesses the minimum variance among all possible linear unbiased estimators).

Let us unpack the seven classical assumptions with mathematical precision and practical intuition:

---

#### 1. Linearity in Parameters
- **Definition**: The conditional expectation of $y$ is a linear combination of the unknown parameters $\\boldsymbol{\\beta}$:
  $$y = \\beta_0 + \\beta_1 f_1(\\mathbf{x}) + \\dots + \\beta_p f_p(\\mathbf{x}) + \\varepsilon$$
- **Crucial Nuance**: Linearity applies to the **coefficients $\\boldsymbol{\\beta}$**, *not* necessarily to the raw features $\\mathbf{x}$! For example, $y = \\beta_0 + \\beta_1 x_1 + \\beta_2 x_1^2 + \\beta_3 \\log(x_2)$ is fully linear in parameters and solved by OLS without modification.
- **Consequence of Violation**: Structural underfitting, biased predictions, systematically curved residuals.
- **Diagnostic**: Residuals versus fitted values plot (curvature detection).
- **Remedy**: Polynomial expansions, logarithmic/spline transformations, interaction terms.

---

#### 2. Strict Exogeneity (Zero Conditional Mean)
- **Definition**: The expected value of the unobserved disturbance conditional on the design matrix is identically zero:
  $$\\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\mathbf{0}$$
- **Why It Matters**: This is the fundamental requirement for $\\hat{\\boldsymbol{\\beta}}$ to be an **unbiased estimator** of $\\boldsymbol{\\beta}^*$:
  $$\\mathbb{E}[\\hat{\\boldsymbol{\\beta}} \\mid \\mathbf{X}] = \\mathbb{E}[(\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T(\\mathbf{X}\\boldsymbol{\\beta} + \\boldsymbol{\\varepsilon}) \\mid \\mathbf{X}] = \\boldsymbol{\\beta} + (\\mathbf{X}^T\\mathbf{X})^{-1}\\mathbf{X}^T \\mathbb{E}[\\boldsymbol{\\varepsilon} \\mid \\mathbf{X}] = \\boldsymbol{\\beta}$$
- **Consequence of Violation**: Permanent parameter bias and inconsistency that does not vanish even as $n \\to \\infty$.
- **Causes**: Omitted confounders, simultaneity/reverse causality, covariate measurement error.
- **Diagnostic**: Domain theory, DAGs (Directed Acyclic Graphs), residual-vs-regressor checks.
- **Remedy**: Instrumental variables (2SLS), panel fixed effects, randomized controlled trials.

---

#### 3. Homoscedasticity (Constant Error Variance)
- **Definition**: The variance of the error term conditional on $\\mathbf{X}$ is constant across all observations:
  $$\\text{Var}(\\varepsilon_i \\mid \\mathbf{X}) = \\sigma^2 \\quad \\forall i \\in \\{1, \\dots, n\\}$$
  In matrix terms: $\\mathbb{E}[\\boldsymbol{\\varepsilon}\\boldsymbol{\\varepsilon}^T \\mid \\mathbf{X}] = \\sigma^2 \\mathbf{I}_n$.
- **Why It Matters**: When errors are homoscedastic, OLS achieves minimum variance (Gauss-Markov) and classical analytical standard error formulas $\\widehat{\\text{Var}}(\\hat{\\boldsymbol{\\beta}}) = \\hat{\\sigma}^2 (\\mathbf{X}^T\\mathbf{X})^{-1}$ are valid.
- **Consequence of Heteroscedasticity**: $\\hat{\\boldsymbol{\\beta}}$ remains unbiased! However, OLS is no longer BLUE, and classical standard errors are biased, leading to invalid $p$-values and misleading confidence intervals.
- **Diagnostic**: Scale-Location plot, Breusch-Pagan / White test.
- **Remedy**: White-Huber heteroscedasticity-robust standard errors (HC0-HC3), Weighted Least Squares (WLS), log-transforming the target.

---

#### 4. Independence of Errors (No Autocorrelation)
- **Definition**: Covariance between disturbances of distinct observations is zero:
  $$\\text{Cov}(\\varepsilon_i, \\varepsilon_j \\mid \\mathbf{X}) = 0 \\quad \\forall i \\neq j$$
- **Context**: Violated when data has inherent ordering: time series (past shocks persist), spatial data (neighboring regions share microclimates), or clustered panel data (repeated students within schools).
- **Consequence of Violation**: OLS remains unbiased, but standard errors are severely underestimated (false sense of statistical precision; spuriously tiny $p$-values).
- **Diagnostic**: Durbin-Watson statistic, Autocorrelation Function (ACF) plot on residuals.
- **Remedy**: Autoregressive ARMA error modeling, Newey-West HAC standard errors, cluster-robust standard errors.

---

#### 5. Absence of Perfect Multicollinearity (Full Column Rank)
- **Definition**: The design matrix $\\mathbf{X}$ has full column rank:
  $$\\text{rank}(\\mathbf{X}) = p + 1$$
  No feature is an exact linear combination of any other features.
- **Consequence of Violation**:
  - *Perfect Collinearity*: $\\mathbf{X}^T\\mathbf{X}$ is singular; infinite parameter vectors achieve identical RSS; OLS cannot estimate individual weights.
  - *Near Collinearity*: Extreme standard errors, wide confidence intervals, coefficient instability under minute data perturbations.
- **Diagnostic**: Variance Inflation Factor (VIF), condition index $\\kappa(\\mathbf{X})$, correlation heatmap.
- **Remedy**: Dropping redundant columns, PCA/feature extraction, L2 Ridge regularization.

---

#### 6. Normality of Residuals
- **Definition**: The disturbance vector is distributed as multivariate normal:
  $$\\boldsymbol{\\varepsilon} \\mid \\mathbf{X} \\sim \\mathcal{N}(\\mathbf{0}, \\sigma^2 \\mathbf{I}_n)$$
- **Crucial Clarification**:
  - Normality of errors is **NOT** required for OLS point estimation, consistency, or predictive validity!
  - By the Central Limit Theorem (CLT), as sample size $n$ grows moderate to large ($n > 50$), the sampling distribution of $\\hat{\\boldsymbol{\\beta}}$ converges to asymptotic normality regardless of error distribution shape.
  - Normality is strictly required only for exact small-sample Student's $t$ and Fisher's $F$ test statistics.
  - **Features do NOT need to be normally distributed**: Binary flags, counts, and skewed regressors are completely valid in linear regression.
- **Diagnostic**: Normal Q-Q plot, Jarque-Bera test, Shapiro-Wilk test.
- **Remedy**: Bootstrapping standard errors, target transformation (Box-Cox / log), quantile regression.

---

#### 7. Appropriate Sampling and Measurement Validity
- **Definition**: Observations are drawn representatively from the target population without selection bias or severe measurement error in covariates.
- **Consequence of Measurement Error**: Noise in $y$ merely increases residual variance $\\sigma^2$. However, measurement noise in $x$ causes **attenuation bias**, systematically shrinking $\\hat{\\beta}_1$ toward zero!"""))

    return cells

if __name__ == "__main__":
    c = get_cells()
    print(f"part05_interpretation_and_assumptions.py generated {len(c)} cells successfully.")
